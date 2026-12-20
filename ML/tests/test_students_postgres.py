"""
Student endpoints against real PostgreSQL (M3 Stage 2).

Most tests run the API with get_db overridden to a session inside an outer
transaction that is rolled back afterwards, so they leave no data. Tests of
rollback, session cleanup and locking use the real get_db with real commits
and delete their own rows (codes starting with "PGTEST-").

Needs TEST_DATABASE_URL (see pg_support.py); skipped with the reason shown
otherwise.
"""

import threading
import time
import uuid
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from API import main as api
from API.db import Intervention, RiskAssessment, Student
from API.db import database
from API.db import students as repository
from API.db.database import get_db

import pg_support


pytestmark = pytest.mark.postgres

TEST_URL = pg_support.require_test_database()
ERROR_KEYS = {"error", "message", "detail"}
SQL_WORDS = ("duplicate key", "ix_students", "UniqueViolation", "IntegrityError", "psycopg", "INSERT", "Traceback")


@pytest.fixture(scope="module")
def engine():
    yield from pg_support.migrated_engine(TEST_URL)


@pytest.fixture
def db(engine):
    with pg_support.rolled_back_session(engine) as session:
        yield session


@pytest.fixture
def client(db):
    """API client whose database work is rolled back after the test."""

    def override():
        yield db

    api.app.dependency_overrides[get_db] = override
    try:
        with TestClient(api.app, raise_server_exceptions=False) as c:
            yield c
    finally:
        api.app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def committing(engine, monkeypatch):
    """
    The real get_db, bound to the test database, with real commits.
    Yields (client, factory); rows with codes starting with PGTEST- are deleted afterwards.
    """

    factory = sessionmaker(bind=engine, expire_on_commit=False)

    def session_factory():
        return factory

    session_factory.cache_clear = lambda: None      # dispose_engine() at app shutdown expects it
    monkeypatch.setattr(database, "get_session_factory", session_factory)
    api.app.dependency_overrides.pop(get_db, None)
    try:
        with TestClient(api.app, raise_server_exceptions=False) as c:
            yield c, factory
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM students WHERE student_code LIKE 'PGTEST-%'"))


def student_body(code="S-0001", **changes):
    data = dict(student_code=code, name="Test Student", department="CS", semester="Year 2", enrollment_year=2024)
    data.update(changes)
    return data


def create(client, code="S-0001", **changes):
    response = client.post("/students", json=student_body(code, **changes))
    assert response.status_code == 201, response.text
    return response.json()


def assert_error(response, status, error):
    assert response.status_code == status, response.text
    payload = response.json()
    assert set(payload) == ERROR_KEYS and payload["error"] == error
    for word in SQL_WORDS:
        assert word not in response.text, word
    return payload


# ------------------------------------------------------------
# Create and retrieve
# ------------------------------------------------------------

def test_create_student(client):
    response = client.post("/students", json=student_body("  S-0001 ", name="  Asha Rao ", department=" CS "))

    assert response.status_code == 201
    student = response.json()
    assert set(student) == {"id", "student_code", "name", "department", "semester", "enrollment_year",
                            "created_at", "updated_at"}
    assert uuid.UUID(student["id"]).version == 4
    assert (student["student_code"], student["name"], student["department"]) == ("S-0001", "Asha Rao", "CS")
    assert student["semester"] == "Year 2" and student["enrollment_year"] == 2024
    assert response.headers["Location"] == f"/students/{student['id']}"
    for stamp in ("created_at", "updated_at"):
        assert datetime.fromisoformat(student[stamp]).tzinfo is not None


def test_retrieve_student(client):
    created = create(client)
    response = client.get(f"/students/{created['id']}")
    assert response.status_code == 200
    assert response.json() == created


def test_created_student_is_in_the_database(client, db):
    created = create(client)
    row = db.get(Student, uuid.UUID(created["id"]))
    assert row.student_code == "S-0001" and row.semester == "Year 2"


# ------------------------------------------------------------
# List, pagination, filters
# ------------------------------------------------------------

@pytest.fixture
def five_students(client):
    rows = [
        ("S-005", "CS", "Year 1"), ("S-001", "Arts", "Year 2"), ("S-004", "CS", "Year 2"),
        ("S-002", "Business", "Year 3"), ("S-003", "CS", "Year 3"),
    ]
    return {code: create(client, code, department=dept, semester=sem) for code, dept, sem in rows}


def codes(response):
    return [s["student_code"] for s in response.json()["items"]]


def test_list_students_in_deterministic_order(client, five_students):
    response = client.get("/students")
    assert response.status_code == 200
    payload = response.json()
    assert codes(response) == ["S-001", "S-002", "S-003", "S-004", "S-005"]
    assert (payload["total"], payload["limit"], payload["offset"]) == (5, 50, 0)
    assert client.get("/students").json() == payload        # same request, same answer


def test_pagination(client, five_students):
    pages = [client.get(f"/students?limit=2&offset={offset}") for offset in (0, 2, 4, 6)]
    assert [codes(p) for p in pages] == [["S-001", "S-002"], ["S-003", "S-004"], ["S-005"], []]
    assert all(p.json()["total"] == 5 for p in pages)
    assert pages[1].json()["limit"] == 2 and pages[1].json()["offset"] == 2


def test_department_filter(client, five_students):
    response = client.get("/students?department=CS")
    assert codes(response) == ["S-003", "S-004", "S-005"] and response.json()["total"] == 3
    assert client.get("/students?department=cs").json()["total"] == 0          # exact match
    assert codes(client.get("/students?department=%20CS%20")) == ["S-003", "S-004", "S-005"]  # trimmed


def test_semester_filter(client, five_students):
    assert codes(client.get("/students?semester=Year%202")) == ["S-001", "S-004"]
    assert client.get("/students?semester=Year%204").json() == {"items": [], "total": 0, "limit": 50, "offset": 0}


def test_combined_filters_and_pagination(client, five_students):
    response = client.get("/students?department=CS&semester=Year%203")
    assert codes(response) == ["S-003"]
    response = client.get("/students?department=CS&limit=1&offset=1")
    assert codes(response) == ["S-004"] and response.json()["total"] == 3


# ------------------------------------------------------------
# Update
# ------------------------------------------------------------

def test_update_student(client):
    created = create(client)
    response = client.patch(f"/students/{created['id']}", json={
        "student_code": "S-0002", "name": "New Name", "department": "Engineering",
        "semester": "Year 3", "enrollment_year": 2023,
    })
    assert response.status_code == 200
    updated = response.json()
    assert updated["id"] == created["id"] and updated["created_at"] == created["created_at"]
    assert (updated["student_code"], updated["name"], updated["department"], updated["semester"],
            updated["enrollment_year"]) == ("S-0002", "New Name", "Engineering", "Year 3", 2023)
    assert client.get(f"/students/{created['id']}").json() == updated


def test_partial_update_changes_only_sent_fields(client):
    created = create(client)
    response = client.patch(f"/students/{created['id']}", json={"semester": "Year 3"})
    assert response.status_code == 200
    updated = response.json()
    assert updated["semester"] == "Year 3"
    for field in ("student_code", "name", "department", "enrollment_year", "created_at"):
        assert updated[field] == created[field], field


def test_partial_update_trims_text(client):
    created = create(client)
    assert client.patch(f"/students/{created['id']}", json={"name": "  Trimmed  "}).json()["name"] == "Trimmed"


def test_update_to_the_same_code_is_allowed(client):
    created = create(client)
    assert client.patch(f"/students/{created['id']}", json={"student_code": "S-0001"}).status_code == 200


# ------------------------------------------------------------
# Duplicates
# ------------------------------------------------------------

def test_duplicate_student_code_on_create_is_409(client):
    create(client, "S-DUP")
    payload = assert_error(client.post("/students", json=student_body("S-DUP", name="Other")), 409, "conflict")
    assert payload["detail"] == [{"field": "student_code", "message": "Already used by another student.",
                                  "type": "duplicate"}]
    assert client.get("/students").json()["total"] == 1


def test_duplicate_detected_after_trimming(client):
    create(client, "S-DUP")
    assert_error(client.post("/students", json=student_body("  S-DUP  ")), 409, "conflict")


def test_codes_are_stored_in_upper_case_and_compared_case_insensitively(client):
    # Security review F1: cs-2026-001 and CS-2026-001 must not be two students.
    created = create(client, "cs-2026-001")
    assert created["student_code"] == "CS-2026-001"
    assert client.get(f"/students/{created['id']}").json()["student_code"] == "CS-2026-001"
    assert_error(client.post("/students", json=student_body("CS-2026-001")), 409, "conflict")
    assert_error(client.post("/students", json=student_body(" Cs-2026-001\t")), 409, "conflict")

    other = create(client, "CS-2026-002")
    response = client.patch(f"/students/{other['id']}", json={"student_code": "cs-2026-001"})
    assert_error(response, 409, "conflict")
    renamed = client.patch(f"/students/{other['id']}", json={"student_code": "cs-2026-003"})
    assert renamed.status_code == 200 and renamed.json()["student_code"] == "CS-2026-003"


def test_unicode_look_alike_code_is_rejected_not_stored(client, db):
    create(client, "SEC-A")
    for look_alike in ("SEC-\u0410", "SEC-\uff21", "SEC-A\u200b", "SEC\u00a0A", "SEC-A\u0301"):
        response = client.post("/students", json=student_body(look_alike))
        assert response.status_code == 422, look_alike
    assert db.scalar(select(func.count()).select_from(Student)) == 1


def test_department_filter_matches_either_unicode_form(client):
    import unicodedata
    create(client, "S-0001", department=unicodedata.normalize("NFD", "Économie"))
    response = client.get("/students", params={"department": unicodedata.normalize("NFC", "Économie")})
    assert response.json()["total"] == 1


def test_duplicate_student_code_on_update_is_409_and_changes_nothing(client):
    first, second = create(client, "S-A"), create(client, "S-B")
    assert_error(client.patch(f"/students/{second['id']}", json={"student_code": "S-A", "name": "Changed"}),
                 409, "conflict")
    assert client.get(f"/students/{second['id']}").json() == second
    assert client.get(f"/students/{first['id']}").json() == first


def test_session_usable_after_a_conflict(client):
    create(client, "S-DUP")
    assert client.post("/students", json=student_body("S-DUP")).status_code == 409
    assert client.post("/students", json=student_body("S-NEXT")).status_code == 201


# ------------------------------------------------------------
# Missing students
# ------------------------------------------------------------

@pytest.mark.parametrize("method", ["get", "patch", "delete"])
def test_missing_student_is_404(client, method):
    kwargs = {"json": {"name": "X"}} if method == "patch" else {}
    response = getattr(client, method)(f"/students/{uuid.uuid4()}", **kwargs)
    payload = assert_error(response, 404, "not_found")
    assert payload["detail"][0]["field"] == "student_id"


# ------------------------------------------------------------
# Deletion policy
# ------------------------------------------------------------

def add_assessment(db, student_id):
    db.add(RiskAssessment(student_id=uuid.UUID(student_id), model_version="2.0.0", risk_probability=0.7,
                          relative_risk_percentile=95.0, risk_level="High"))
    db.commit()     # committed history (inside the test's outer transaction, rolled back afterwards)


def add_intervention(db, student_id):
    db.add(Intervention(student_id=uuid.UUID(student_id), intervention_type="academic_support",
                        description="Mentoring", priority="High"))
    db.commit()


def test_delete_student_without_history(client):
    created = create(client)
    response = client.delete(f"/students/{created['id']}")
    assert response.status_code == 204 and response.content == b""
    assert_error(client.get(f"/students/{created['id']}"), 404, "not_found")


@pytest.mark.parametrize("history", ["assessment", "intervention", "both"])
def test_delete_refused_when_history_exists(client, db, history):
    created = create(client)
    if history in ("assessment", "both"):
        add_assessment(db, created["id"])
    if history in ("intervention", "both"):
        add_intervention(db, created["id"])

    payload = assert_error(client.delete(f"/students/{created['id']}"), 409, "conflict")
    assert payload["detail"][0]["type"] == "has_history"
    assert "history" in payload["message"]

    # Nothing was deleted.
    assert client.get(f"/students/{created['id']}").status_code == 200
    sid = uuid.UUID(created["id"])
    expected_assessments = 1 if history in ("assessment", "both") else 0
    expected_interventions = 1 if history in ("intervention", "both") else 0
    assert db.scalar(select(text("count(*)")).select_from(RiskAssessment).where(RiskAssessment.student_id == sid)) \
        == expected_assessments
    assert db.scalar(select(text("count(*)")).select_from(Intervention).where(Intervention.student_id == sid)) \
        == expected_interventions
    assert f"{expected_assessments} risk assessment(s) and {expected_interventions} intervention(s)" \
        in payload["message"]


def test_delete_waits_for_a_concurrent_assessment_and_then_refuses(engine, committing):
    # An assessment being inserted (uncommitted) holds a lock on the student
    # row; delete_student's SELECT ... FOR UPDATE waits for it, then sees the
    # committed assessment and refuses. Without the lock, the cascade could
    # delete the new assessment.
    client, factory = committing
    student = create(client, "PGTEST-LOCK")
    sid = uuid.UUID(student["id"])

    writer = engine.connect()
    tx = writer.begin()
    writer.execute(text(
        "INSERT INTO risk_assessments (student_id, model_version, risk_probability, relative_risk_percentile, "
        "risk_level) VALUES (:sid, '2.0.0', 0.7, 95, 'High')"), {"sid": sid})

    outcome = {}

    def delete():
        with factory() as session:
            try:
                repository.delete_student(session, sid)
                outcome["result"] = "deleted"
            except repository.StudentHasHistory as exc:
                outcome["result"] = ("refused", exc.assessments)

    thread = threading.Thread(target=delete)
    thread.start()
    time.sleep(0.5)
    assert thread.is_alive(), "delete did not wait for the concurrent insert"
    tx.commit()
    writer.close()
    thread.join(timeout=10)

    assert outcome["result"] == ("refused", 1)
    with factory() as session:
        assert session.get(Student, sid) is not None
        session.execute(text("DELETE FROM risk_assessments WHERE student_id = :sid"), {"sid": sid})
        session.commit()


# ------------------------------------------------------------
# Real sessions: commit, rollback, cleanup
# ------------------------------------------------------------

def test_sessions_are_returned_to_the_pool(engine, committing):
    client, _ = committing
    student = create(client, "PGTEST-POOL")
    client.get("/students")
    client.get(f"/students/{student['id']}")
    client.patch(f"/students/{student['id']}", json={"semester": "Year 3"})
    client.post("/students", json=student_body("PGTEST-POOL"))          # 409
    client.get(f"/students/{uuid.uuid4()}")                              # 404
    client.post("/students", json={"student_code": ""})                  # 422
    client.delete(f"/students/{student['id']}")                          # 204

    assert engine.pool.checkedout() == 0


def test_failed_operation_rolls_back(engine, committing, monkeypatch):
    client, factory = committing
    original_commit = Session.commit

    def fail_after_flush(session, student):
        session.flush()                        # the INSERT reaches the database...
        raise RuntimeError("simulated failure before commit")

    monkeypatch.setattr(repository, "_commit", fail_after_flush)
    response = client.post("/students", json=student_body("PGTEST-ROLLBACK"))

    assert response.status_code == 500
    assert response.json() == {"error": "internal_error", "message": "An unexpected error occurred.", "detail": []}
    assert "simulated" not in response.text
    with factory() as session:                 # ...but was rolled back
        assert session.scalars(select(Student).where(Student.student_code == "PGTEST-ROLLBACK")).first() is None
    assert engine.pool.checkedout() == 0
    assert Session.commit is original_commit


def test_patch_of_a_student_deleted_meanwhile_is_404(engine, committing, monkeypatch):
    # The row is loaded, then deleted by another connection before the UPDATE
    # is committed. This used to raise StaleDataError (500).
    client, factory = committing
    student = create(client, "PGTEST-RACE")
    original = repository.get_student

    def load_then_delete_elsewhere(session, student_id):
        loaded = original(session, student_id)
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM students WHERE id = :id"), {"id": student_id})
        return loaded

    monkeypatch.setattr(repository, "get_student", load_then_delete_elsewhere)
    response = client.patch(f"/students/{student['id']}", json={"name": "Renamed"})

    assert_error(response, 404, "not_found")
    with factory() as session:
        assert session.get(Student, uuid.UUID(student["id"])) is None
    assert engine.pool.checkedout() == 0


@pytest.mark.parametrize("method", ["get", "post"])
def test_unmigrated_database_is_503_not_500(client, db, method):
    # Real PostgreSQL error for a database whose migrations were not applied:
    # point this transaction at an empty schema (all rolled back afterwards).
    # One request per test: the error aborts the shared test transaction.
    db.execute(text("CREATE SCHEMA pgtest_unmigrated"))
    db.execute(text("SET LOCAL search_path TO pgtest_unmigrated"))

    kwargs = {"json": student_body("S-0001")} if method == "post" else {}
    response = getattr(client, method)("/students", **kwargs)
    assert_error(response, 503, "database_unavailable")
    assert "relation" not in response.text


def test_database_errors_do_not_log_student_data(engine, client, db, caplog, monkeypatch):
    # Security review M1: a real driver error during an INSERT used to write the
    # SQL parameters (name, code) to the log. Make the INSERT time out on a lock.
    import logging
    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)
    db.execute(text("SET LOCAL lock_timeout = '200ms'"))
    locker = engine.connect()
    lock_tx = locker.begin()
    locker.execute(text("LOCK TABLE students IN ACCESS EXCLUSIVE MODE"))
    try:
        with caplog.at_level(logging.WARNING, logger="student_root"):
            response = client.post("/students", json=student_body("PRIVATE-CODE-77", name="Private Person Name"))
    finally:
        lock_tx.rollback()
        locker.close()

    # A lock timeout is "busy, try again", not an outage (Stage 4 review L1).
    assert_error(response, 503, "database_busy")
    assert response.headers["Retry-After"] == "5"
    assert "LockNotAvailable" in caplog.text                 # the error was logged...
    for value in ("Private Person Name", "PRIVATE-CODE-77"):
        assert value not in caplog.text                       # ...without the student's data
        assert value not in response.text


def test_check_violation_is_logged_without_student_data(client, caplog, monkeypatch):
    # Security review F2/F3: a real PostgreSQL check violation. Its DETAIL
    # ("Failing row contains (...)") quotes the row; the log must not.
    # Simulates a bug that writes a value validation would have refused.
    import logging
    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)
    original = repository.create_student

    def write_blank_semester(session, data):
        return original(session, {**data, "semester": "   "})

    monkeypatch.setattr(repository, "create_student", write_blank_semester)
    with caplog.at_level(logging.ERROR, logger="student_root"):
        response = client.post("/students", json=student_body("FAKE-CODE-991", name="Fake Student Name"))

    assert response.status_code == 500
    assert response.json() == {"error": "internal_error", "message": "An unexpected error occurred.", "detail": []}
    for secret in ("Fake Student Name", "FAKE-CODE-991", "Failing row", "DETAIL"):
        assert secret not in caplog.text, secret
        assert secret not in response.text
    # ...but the log still says what failed and where.
    assert "IntegrityError/CheckViolation" in caplog.text and "sqlstate=23514" in caplog.text
    assert "table=students" in caplog.text and "constraint=ck_students_semester_not_blank" in caplog.text
    assert "_commit" in caplog.text and "students.py" in caplog.text


def test_largest_accepted_offset_works(client):
    from API.schemas import PG_BIGINT_MAX
    create(client, "S-0001")
    response = client.get(f"/students?offset={PG_BIGINT_MAX}")
    assert response.status_code == 200, response.text
    assert response.json()["items"] == [] and response.json()["total"] == 1


def test_postgresql_rejects_nul_so_validation_must(db):
    # Evidence for the NUL validation rule: the database itself cannot handle it.
    from sqlalchemy.exc import DataError
    with pytest.raises(DataError):
        repository.list_students(db, limit=1, offset=0, department="C\x00S")


def test_delete_is_committed(committing):
    # Security review T1: the delete must persist beyond the request. Checked
    # from a separate session (the rolled-back client fixture cannot see a
    # missing commit).
    client, factory = committing
    student = create(client, "PGTEST-DELETE")
    assert client.delete(f"/students/{student['id']}").status_code == 204
    with factory() as session:
        assert session.get(Student, uuid.UUID(student["id"])) is None


def test_committed_changes_persist_and_updated_at_advances(committing):
    client, factory = committing
    created = create(client, "PGTEST-COMMIT")
    time.sleep(0.01)
    updated = client.patch(f"/students/{created['id']}", json={"name": "Renamed"}).json()

    assert datetime.fromisoformat(updated["updated_at"]) > datetime.fromisoformat(created["updated_at"])
    assert updated["created_at"] == created["created_at"]
    with factory() as session:
        assert session.get(Student, uuid.UUID(created["id"])).name == "Renamed"


def test_conflict_rolls_back_and_releases_the_connection(engine, committing):
    client, factory = committing
    create(client, "PGTEST-DUP")
    assert client.post("/students", json=student_body("PGTEST-DUP", name="Second")).status_code == 409
    with factory() as session:
        rows = session.scalars(select(Student).where(Student.student_code == "PGTEST-DUP")).all()
        assert [r.name for r in rows] == ["Test Student"]
    assert engine.pool.checkedout() == 0


def test_prediction_still_works_alongside_the_database(client):
    from API.schemas import EXAMPLE_REQUEST
    response = client.post("/predict", json=EXAMPLE_REQUEST)
    assert response.status_code == 200 and response.json()["risk_probability"] == 0.7602
