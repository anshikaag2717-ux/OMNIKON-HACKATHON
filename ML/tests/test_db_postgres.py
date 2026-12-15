"""
PostgreSQL integration tests (M3 Stage 1): migrations and what the database
itself enforces. These need a real, disposable PostgreSQL database:

    TEST_DATABASE_URL=postgresql+psycopg://<user>:<password>@localhost:5432/student_root_test

* Not set: every test here is SKIPPED, and pytest reports why. No other
  database (e.g. SQLite) is substituted.
* Set but unreachable: the tests FAIL, so a broken setup is not mistaken
  for a pass.
* The schema of that database is dropped and rebuilt with the Alembic
  migrations, so its name must contain "test".

Each data test runs in a transaction that is rolled back afterwards.

Run only these:  python -m pytest ML/tests -m postgres
"""

import uuid
from datetime import date, datetime, timedelta, timezone

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session, sessionmaker

from API.db import Base, Intervention, RiskAssessment, Student
from API.db import database
from API.db.schemas import InterventionRead, RiskAssessmentRead, StudentRead

from conftest import ML_DIR


pytestmark = pytest.mark.postgres

_RAW_URL = database.get_setting(database.TEST_DATABASE_URL_ENV)
if _RAW_URL is None:
    pytest.skip(
        "TEST_DATABASE_URL is not set: PostgreSQL integration tests were NOT run "
        "(see ML/.env.example).",
        allow_module_level=True,
    )

TEST_URL = database.normalise_database_url(_RAW_URL, database.TEST_DATABASE_URL_ENV)
if "test" not in TEST_URL.database.lower():
    raise RuntimeError(
        f"TEST_DATABASE_URL points at database '{TEST_URL.database}'. These tests drop and recreate "
        "its schema, so its name must contain 'test'."
    )

TABLES = {"students", "risk_assessments", "interventions"}


def alembic_config():
    cfg = Config(str(ML_DIR / "alembic.ini"))
    cfg.attributes["database_url"] = TEST_URL.render_as_string(hide_password=False)
    cfg.attributes["configure_logger"] = False
    return cfg


def head_revision():
    return ScriptDirectory.from_config(alembic_config()).get_current_head()


def user_tables(connection):
    return set(inspect(connection).get_table_names()) - {"alembic_version"}


@pytest.fixture(scope="module")
def engine():
    eng = database.create_db_engine(TEST_URL)
    try:
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except OperationalError as exc:
        pytest.fail(f"TEST_DATABASE_URL is set but PostgreSQL is unreachable: {exc.orig.__class__.__name__}")

    # Clean slate, then the real migrations (never create_all).
    with eng.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))
    command.upgrade(alembic_config(), "head")

    yield eng
    eng.dispose()


@pytest.fixture
def db(engine):
    """A session inside a transaction that is always rolled back."""

    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint", expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


def make_student(code="S-0001", **changes):
    values = dict(student_code=code, name="Test Student", department="CS", semester="Year 2",
                  enrollment_year=2024)
    values.update(changes)
    return Student(**values)


def make_assessment(**changes):
    values = dict(model_version="2.0.0", risk_probability=0.76, relative_risk_percentile=96.8,
                  risk_level="High",
                  contributing_factors=[{"factor": "GPA", "effect": "increases risk", "contribution": 0.91}],
                  recommendations=[{"title": "Academic mentoring", "priority": "High"}])
    values.update(changes)
    return RiskAssessment(**values)


def make_intervention(**changes):
    values = dict(intervention_type="academic_support", description="Weekly mentoring", priority="High")
    values.update(changes)
    return Intervention(**values)


def assert_violation(session, sqlstate, constraint=None):
    """Flush and expect a PostgreSQL integrity error with this SQLSTATE (and constraint name)."""

    with pytest.raises(IntegrityError) as exc:
        session.flush()
    assert exc.value.orig.sqlstate == sqlstate, exc.value.orig
    if constraint:
        assert exc.value.orig.diag.constraint_name == constraint
    session.rollback()


NOT_NULL, FOREIGN_KEY, UNIQUE, CHECK = "23502", "23503", "23505", "23514"


# ------------------------------------------------------------
# Migrations
# ------------------------------------------------------------

def test_migrations_upgrade_and_downgrade(engine):
    cfg = alembic_config()

    command.downgrade(cfg, "base")
    with engine.connect() as conn:
        assert user_tables(conn) == set()
        assert MigrationContext.configure(conn).get_current_revision() is None

    command.upgrade(cfg, "head")
    with engine.connect() as conn:
        assert user_tables(conn) == TABLES
        assert MigrationContext.configure(conn).get_current_revision() == head_revision()

    # Downgrade/upgrade again: the cycle is repeatable.
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    with engine.connect() as conn:
        assert user_tables(conn) == TABLES


def test_migrated_schema_matches_the_models(engine):
    with engine.connect() as conn:
        context = MigrationContext.configure(conn, opts={"compare_type": True})
        assert compare_metadata(context, Base.metadata) == []


def test_migrated_schema_has_constraints_and_indexes(engine):
    with engine.connect() as conn:
        insp = inspect(conn)
        indexes = {i["name"]: i for i in insp.get_indexes("students")}
        assert indexes["ix_students_student_code"]["unique"]
        assert {"ix_risk_assessments_student_id_assessment_date",
                "ix_risk_assessments_risk_level_assessment_date"} <= {i["name"] for i in insp.get_indexes("risk_assessments")}
        assert {"ix_interventions_student_id_created_at", "ix_interventions_status_due_date",
                "ix_interventions_assessment_id"} <= {i["name"] for i in insp.get_indexes("interventions")}

        fks = {fk["name"]: fk for fk in insp.get_foreign_keys("interventions")}
        assert fks["fk_interventions_student_id_students"]["options"]["ondelete"] == "CASCADE"
        assert fks["fk_interventions_assessment_id_risk_assessments"]["options"]["ondelete"] == "SET NULL"

        types = {c["name"]: c["type"] for c in insp.get_columns("risk_assessments")}
        assert type(types["contributing_factors"]).__name__ == "JSONB"
        assert getattr(types["assessment_date"], "timezone", False) is True


# ------------------------------------------------------------
# Primary keys and required values
# ------------------------------------------------------------

def test_uuid_primary_keys_from_python_and_from_postgres(db):
    student = make_student()
    db.add(student)
    db.flush()
    assert isinstance(student.id, uuid.UUID) and student.id.version == 4

    # A row inserted outside the ORM gets its UUID from gen_random_uuid().
    generated = db.execute(text(
        "INSERT INTO students (student_code, name, department, semester, enrollment_year) "
        "VALUES ('S-RAW', 'Raw Insert', 'Arts', 'Year 1', 2025) RETURNING id"
    )).scalar_one()
    assert isinstance(generated, uuid.UUID) and generated.version == 4


def test_student_code_must_be_unique(db):
    db.add(make_student("S-DUP"))
    db.flush()
    db.add(make_student("S-DUP", name="Someone Else"))
    assert_violation(db, UNIQUE, "ix_students_student_code")


@pytest.mark.parametrize("field", ["student_code", "name", "department", "semester", "enrollment_year"])
def test_student_required_fields(db, field):
    db.add(make_student(**{field: None}))
    assert_violation(db, NOT_NULL)


@pytest.mark.parametrize("changes,constraint", [
    ({"student_code": "   "}, "ck_students_student_code_not_blank"),
    ({"name": ""}, "ck_students_name_not_blank"),
    ({"department": " "}, "ck_students_department_not_blank"),
    ({"enrollment_year": 1850}, "ck_students_enrollment_year_range"),
])
def test_student_checks(db, changes, constraint):
    db.add(make_student(**changes))
    assert_violation(db, CHECK, constraint)


@pytest.mark.parametrize("field", ["model_version", "risk_probability", "relative_risk_percentile", "risk_level"])
def test_assessment_required_fields(db, field):
    student = make_student()
    student.assessments.append(make_assessment(**{field: None}))
    db.add(student)
    assert_violation(db, NOT_NULL)


@pytest.mark.parametrize("changes,constraint", [
    ({"risk_probability": 1.2}, "ck_risk_assessments_risk_probability_range"),
    ({"risk_probability": -0.01}, "ck_risk_assessments_risk_probability_range"),
    ({"relative_risk_percentile": 100.5}, "ck_risk_assessments_relative_risk_percentile_range"),
    ({"risk_level": "Extreme"}, "ck_risk_assessments_risk_level_allowed"),
    ({"risk_level": "high"}, "ck_risk_assessments_risk_level_allowed"),
    ({"contributing_factors": {"factor": "GPA"}}, "ck_risk_assessments_contributing_factors_is_array"),
    ({"recommendations": "none"}, "ck_risk_assessments_recommendations_is_array"),
])
def test_assessment_checks(db, changes, constraint):
    student = make_student()
    student.assessments.append(make_assessment(**changes))
    db.add(student)
    assert_violation(db, CHECK, constraint)


@pytest.mark.parametrize("changes,constraint", [
    ({"status": "done"}, "ck_interventions_status_allowed"),
    ({"priority": "Urgent"}, "ck_interventions_priority_allowed"),
    ({"intervention_type": " "}, "ck_interventions_intervention_type_not_blank"),
    ({"status": "completed"}, "ck_interventions_completed_at_matches_status"),          # no completed_at
    ({"completed_at": datetime.now(timezone.utc)}, "ck_interventions_completed_at_matches_status"),  # not completed
])
def test_intervention_checks(db, changes, constraint):
    student = make_student()
    student.interventions.append(make_intervention(**changes))
    db.add(student)
    assert_violation(db, CHECK, constraint)


@pytest.mark.parametrize("field", ["intervention_type", "description", "priority"])
def test_intervention_required_fields(db, field):
    student = make_student()
    student.interventions.append(make_intervention(**{field: None}))
    db.add(student)
    assert_violation(db, NOT_NULL)


def test_intervention_defaults(db):
    student = make_student()
    intervention = make_intervention()
    student.interventions.append(intervention)
    db.add(student)
    db.flush()
    db.refresh(intervention)
    assert intervention.status == "planned"
    assert intervention.assessment_id is None and intervention.completed_at is None
    assert intervention.created_at.tzinfo is not None


# ------------------------------------------------------------
# Foreign keys and relationships
# ------------------------------------------------------------

def test_assessment_needs_an_existing_student(db):
    db.add(make_assessment(student_id=uuid.uuid4()))
    assert_violation(db, FOREIGN_KEY, "fk_risk_assessments_student_id_students")


def test_intervention_needs_existing_student_and_assessment(db):
    db.add(make_intervention(student_id=uuid.uuid4()))
    assert_violation(db, FOREIGN_KEY, "fk_interventions_student_id_students")

    student = make_student()
    db.add(student)
    db.flush()
    db.add(make_intervention(student_id=student.id, assessment_id=uuid.uuid4()))
    assert_violation(db, FOREIGN_KEY, "fk_interventions_assessment_id_risk_assessments")


def test_assessment_history_newest_first(db):
    student = make_student()
    base = datetime(2026, 9, 1, tzinfo=timezone.utc)
    for days, probability in [(0, 0.40), (60, 0.81), (30, 0.55)]:
        student.assessments.append(make_assessment(
            assessment_date=base + timedelta(days=days), risk_probability=probability,
            risk_level="High" if probability > 0.58 else "Medium",
        ))
    db.add(student)
    db.flush()
    db.expire_all()

    loaded = db.get(Student, student.id)
    assert [a.risk_probability for a in loaded.assessments] == [0.81, 0.55, 0.40]
    assert all(a.student is loaded for a in loaded.assessments)

    latest = db.scalars(select(RiskAssessment).where(RiskAssessment.student_id == student.id)
                        .order_by(RiskAssessment.assessment_date.desc()).limit(1)).one()
    assert latest.risk_probability == 0.81


def test_intervention_links_student_and_assessment(db):
    student = make_student()
    assessment = make_assessment()
    student.assessments.append(assessment)
    intervention = make_intervention(student=student, assessment=assessment, due_date=date(2026, 12, 22))
    db.add(student)
    db.flush()
    db.expire_all()

    loaded = db.get(Intervention, intervention.id)
    assert loaded.student.student_code == "S-0001"
    assert loaded.assessment.id == assessment.id
    assert [i.id for i in loaded.assessment.interventions] == [intervention.id]
    assert [i.id for i in loaded.student.interventions] == [intervention.id]


def test_deleting_an_assessment_keeps_interventions_and_clears_the_link(db):
    student = make_student()
    assessment = make_assessment()
    student.assessments.append(assessment)
    intervention = make_intervention(student=student, assessment=assessment)
    db.add(student)
    db.flush()

    db.execute(text("DELETE FROM risk_assessments WHERE id = :id"), {"id": assessment.id})
    db.expire_all()

    kept = db.get(Intervention, intervention.id)
    assert kept is not None and kept.assessment_id is None


def test_deleting_a_student_deletes_their_records(db):
    student, other = make_student("S-A"), make_student("S-B")
    for s in (student, other):
        assessment = make_assessment()
        s.assessments.append(assessment)
        s.interventions.append(make_intervention(assessment=assessment))
    db.add_all([student, other])
    db.flush()

    db.delete(student)        # ORM delete; the database cascades (passive_deletes)
    db.flush()

    count = lambda model, sid: db.scalar(select(text("count(*)")).select_from(model).where(model.student_id == sid))
    assert count(RiskAssessment, student.id) == 0 and count(Intervention, student.id) == 0
    assert count(RiskAssessment, other.id) == 1 and count(Intervention, other.id) == 1


def test_database_level_cascade_without_the_orm(db):
    student = make_student()
    student.assessments.append(make_assessment())
    student.interventions.append(make_intervention())
    db.add(student)
    db.flush()

    db.execute(text("DELETE FROM students WHERE id = :id"), {"id": student.id})
    assert db.scalar(text("SELECT count(*) FROM risk_assessments WHERE student_id = :id"), {"id": student.id}) == 0
    assert db.scalar(text("SELECT count(*) FROM interventions WHERE student_id = :id"), {"id": student.id}) == 0


# ------------------------------------------------------------
# JSONB and timestamps
# ------------------------------------------------------------

def test_jsonb_round_trip_and_query(db):
    student = make_student()
    assessment = make_assessment()
    student.assessments.append(assessment)
    db.add(student)
    db.flush()
    db.expire_all()

    loaded = db.get(RiskAssessment, assessment.id)
    assert loaded.contributing_factors[0]["contribution"] == 0.91
    found = db.scalars(select(RiskAssessment).where(
        RiskAssessment.contributing_factors.contains([{"factor": "GPA"}]))).all()
    assert [a.id for a in found] == [assessment.id]


def test_server_timestamps_are_timezone_aware(db):
    student = make_student()
    db.add(student)
    db.flush()
    db.refresh(student)
    assert student.created_at.tzinfo is not None and student.updated_at.tzinfo is not None
    assert abs(student.created_at - datetime.now(timezone.utc)) < timedelta(minutes=5)


def test_updated_at_advances_on_update(engine):
    # now() is fixed within a transaction, so this uses two committed transactions
    # (and removes its row afterwards).
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    code = f"S-UPD-{uuid.uuid4().hex[:8]}"
    try:
        with factory.begin() as session:
            student = make_student(code)
            session.add(student)
        with factory() as session:
            student = session.scalars(select(Student).where(Student.student_code == code)).one()
            created, first_update = student.created_at, student.updated_at
        with factory.begin() as session:
            session.get(Student, student.id).semester = "Year 3"
        with factory() as session:
            updated = session.get(Student, student.id)
            assert updated.semester == "Year 3"
            assert updated.created_at == created
            assert updated.updated_at > first_update
    finally:
        with factory.begin() as session:
            session.execute(text("DELETE FROM students WHERE student_code = :c"), {"c": code})


# ------------------------------------------------------------
# Sessions
# ------------------------------------------------------------

def test_get_db_returns_connections_to_the_pool(engine, monkeypatch):
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(database, "get_session_factory", lambda: factory)

    generator = database.get_db()
    session = next(generator)
    assert session.execute(text("SELECT 1")).scalar_one() == 1
    assert engine.pool.checkedout() == 1
    with pytest.raises(StopIteration):
        next(generator)
    assert engine.pool.checkedout() == 0


def test_get_db_rolls_back_uncommitted_work_on_error(engine, monkeypatch):
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(database, "get_session_factory", lambda: factory)
    code = f"S-RB-{uuid.uuid4().hex[:8]}"

    generator = database.get_db()
    session = next(generator)
    session.add(make_student(code))
    session.flush()
    with pytest.raises(RuntimeError):
        generator.throw(RuntimeError("route failed"))

    with factory() as check:
        assert check.scalars(select(Student).where(Student.student_code == code)).first() is None
    assert engine.pool.checkedout() == 0


def test_read_schemas_from_database_rows(db):
    student = make_student()
    assessment = make_assessment()
    student.assessments.append(assessment)
    intervention = make_intervention(student=student, assessment=assessment)
    db.add(student)
    db.flush()
    for obj in (student, assessment, intervention):
        db.refresh(obj)

    assert StudentRead.model_validate(student).model_dump(mode="json")["id"] == str(student.id)
    assert RiskAssessmentRead.model_validate(assessment).risk_level == "High"
    assert InterventionRead.model_validate(intervention).status == "planned"
