"""
Interventions against real PostgreSQL (M3 Stage 4).

Most tests run the API with get_db overridden to a session inside an outer
transaction that is rolled back afterwards. Tests of commits, rollback,
logging and locking use the real get_db with real commits and delete their
own rows (student codes starting with "PGTEST-"; assessments and
interventions go with them).

All data is synthetic. Needs TEST_DATABASE_URL (see pg_support.py); skipped
with the reason shown otherwise.
"""

import logging
import threading
import time
import uuid
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from API import main as api
from API.db import Intervention, RiskAssessment, Student
from API.db import interventions as repository
from API.db import database
from API.db.database import get_db
from API.schemas import EXAMPLE_REQUEST

import pg_support


pytestmark = pytest.mark.postgres

TEST_URL = pg_support.require_test_database()
ERROR_KEYS = {"error", "message", "detail"}
VALID = {"intervention_type": "academic_support", "description": "Weekly mentoring.", "priority": "High"}
SUMMARY_KEYS = {"id", "student_id", "student_code", "assessment_id", "intervention_type", "description",
                "assigned_to", "status", "priority", "created_at", "due_date", "completed_at", "has_outcome_notes"}


@pytest.fixture(scope="module")
def engine():
    yield from pg_support.migrated_engine(TEST_URL)


@pytest.fixture
def db(engine):
    with pg_support.rolled_back_session(engine) as session:
        yield session


@pytest.fixture
def client(db):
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
    """The real get_db with real commits; PGTEST- students (and their records) are deleted afterwards."""

    factory = sessionmaker(bind=engine, expire_on_commit=False)

    def session_factory():
        return factory

    session_factory.cache_clear = lambda: None
    monkeypatch.setattr(database, "get_session_factory", session_factory)
    api.app.dependency_overrides.pop(get_db, None)
    try:
        with TestClient(api.app, raise_server_exceptions=False) as c:
            yield c, factory
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM students WHERE student_code LIKE 'PGTEST-%'"))


def new_student(client, code="s-0001", name="Test Student"):
    response = client.post("/students", json={"student_code": code, "name": name, "department": "CS",
                                              "semester": "Year 2", "enrollment_year": 2024})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def new_assessment(client, student_id):
    response = client.post(f"/students/{student_id}/assess", json=EXAMPLE_REQUEST)
    assert response.status_code == 201, response.text
    return response.json()["assessment_id"]


def create(client, student_id, **changes):
    response = client.post(f"/students/{student_id}/interventions", json={**VALID, **changes})
    assert response.status_code == 201, response.text
    return response.json()


def patch(client, intervention_id, body, expected=200):
    response = client.patch(f"/interventions/{intervention_id}", json=body)
    assert response.status_code == expected, response.text
    return response.json()


def assert_error(response, status, error, field=None, error_type=None):
    assert response.status_code == status, response.text
    payload = response.json()
    assert set(payload) == ERROR_KEYS and payload["error"] == error
    for word in ("psycopg", "IntegrityError", "Traceback", "INSERT", "UPDATE", "interventions_"):
        assert word not in response.text, word
    if field:
        details = {d["field"]: d for d in payload["detail"]}
        assert field in details, payload
        if error_type:
            assert details[field]["type"] == error_type
    return payload


def count(db, model=Intervention):
    return db.scalar(select(func.count()).select_from(model))


def stored(db, intervention_id):
    db.expire_all()
    return db.get(Intervention, uuid.UUID(intervention_id))


# ------------------------------------------------------------
# Creating
# ------------------------------------------------------------

def test_create_minimal_intervention(client, db):
    sid = new_student(client)
    response = client.post(f"/students/{sid}/interventions", json=VALID)

    assert response.status_code == 201, response.text
    body = response.json()
    assert response.headers["Location"] == f"/interventions/{body['id']}"
    assert set(body) == SUMMARY_KEYS | {"outcome_notes"}
    assert body["student_id"] == sid and body["student_code"] == "S-0001"
    assert body["status"] == "planned" and body["completed_at"] is None
    assert body["assessment_id"] is None and body["assigned_to"] is None and body["due_date"] is None
    assert body["outcome_notes"] is None and body["has_outcome_notes"] is False
    assert datetime.fromisoformat(body["created_at"]).tzinfo is not None

    row = stored(db, body["id"])
    assert (row.student_id, row.intervention_type, row.description, row.priority, row.status) == \
        (uuid.UUID(sid), "academic_support", "Weekly mentoring.", "High", "planned")


def test_create_with_all_fields_and_own_assessment(client, db):
    sid = new_student(client)
    aid = new_assessment(client, sid)
    body = create(client, sid, intervention_type="  attendance_support ", description="Call about attendance.\n",
                  priority="Critical", status="in_progress", assigned_to="ADVISOR-01", due_date="2027-01-15",
                  assessment_id=aid, outcome_notes="First contact made.")
    assert body["assessment_id"] == aid
    assert body["intervention_type"] == "attendance_support"        # surrounding spaces removed
    assert body["description"] == "Call about attendance."
    assert (body["status"], body["priority"], body["assigned_to"], body["due_date"]) == \
        ("in_progress", "Critical", "ADVISOR-01", "2027-01-15")
    assert body["has_outcome_notes"] is True and body["outcome_notes"] == "First contact made."
    assert body["completed_at"] is None
    assert stored(db, body["id"]).assessment_id == uuid.UUID(aid)


def test_assessment_association_is_optional(client, db):
    sid = new_student(client)
    new_assessment(client, sid)
    body = create(client, sid)
    assert body["assessment_id"] is None and stored(db, body["id"]).assessment_id is None


def test_creating_does_not_change_the_assessment(client, db):
    sid = new_student(client)
    aid = new_assessment(client, sid)
    before = client.get(f"/assessments/{aid}").json()
    create(client, sid, assessment_id=aid)
    assert client.get(f"/assessments/{aid}").json() == before
    assert count(db, RiskAssessment) == 1


@pytest.mark.parametrize("priority", ["Critical", "High", "Medium", "Low"])
def test_every_allowed_priority(client, priority):
    sid = new_student(client)
    assert create(client, sid, priority=priority)["priority"] == priority


def test_same_request_twice_creates_two_records(client, db):
    # No uniqueness rule: two identical actions are two records (a client
    # retry therefore also creates a second record).
    sid = new_student(client)
    first, second = create(client, sid), create(client, sid)
    assert first["id"] != second["id"] and count(db) == 2


def test_missing_student_is_404_and_nothing_is_stored(client, db):
    missing = uuid.uuid4()
    assert_error(client.post(f"/students/{missing}/interventions", json=VALID), 404, "not_found", "student_id")
    assert_error(client.get(f"/students/{missing}/interventions"), 404, "not_found", "student_id")
    assert count(db) == 0


# ------------------------------------------------------------
# Assessment association across students
# ------------------------------------------------------------

def test_another_students_assessment_is_rejected(client, db):
    a, b = new_student(client, "S-A"), new_student(client, "S-B")
    b_assessment = new_assessment(client, b)

    response = client.post(f"/students/{a}/interventions", json={**VALID, "assessment_id": b_assessment})
    payload = assert_error(response, 422, "invalid_input", "assessment_id", "assessment_not_for_student")

    # Same answer as for an assessment that does not exist (no hint that it exists).
    missing = client.post(f"/students/{a}/interventions", json={**VALID, "assessment_id": str(uuid.uuid4())})
    assert missing.status_code == 422 and missing.json() == payload
    assert count(db) == 0
    assert b_assessment not in response.text and "S-B" not in response.text


def test_update_cannot_link_another_students_assessment(client, db):
    a, b = new_student(client, "S-A"), new_student(client, "S-B")
    own, other = new_assessment(client, a), new_assessment(client, b)
    iid = create(client, a)["id"]

    assert_error(client.patch(f"/interventions/{iid}", json={"assessment_id": other}),
                 422, "invalid_input", "assessment_id", "assessment_not_for_student")
    assert stored(db, iid).assessment_id is None

    assert patch(client, iid, {"assessment_id": own})["assessment_id"] == own
    assert patch(client, iid, {"assessment_id": None})["assessment_id"] is None


def test_body_cannot_move_an_intervention_to_another_student(client, db):
    a, b = new_student(client, "S-A"), new_student(client, "S-B")
    response = client.post(f"/students/{a}/interventions", json={**VALID, "student_id": b})
    assert_error(response, 422, "invalid_input", "student_id", "extra_forbidden")
    iid = create(client, a)["id"]
    assert_error(client.patch(f"/interventions/{iid}", json={"student_id": b}), 422, "invalid_input", "student_id")
    assert stored(db, iid).student_id == uuid.UUID(a)


# ------------------------------------------------------------
# Reading and listing
# ------------------------------------------------------------

def test_get_one_and_missing_is_404(client):
    sid = new_student(client)
    body = create(client, sid, outcome_notes="Notes.")
    assert client.get(f"/interventions/{body['id']}").json() == body
    assert_error(client.get(f"/interventions/{uuid.uuid4()}"), 404, "not_found", "intervention_id")
    assert_error(client.patch(f"/interventions/{uuid.uuid4()}", json={"status": "completed"}),
                 404, "not_found", "intervention_id")


def test_lists_carry_identifiers_only_and_no_notes(client):
    sid = new_student(client, name="Zelda Synthetic")
    create(client, sid, outcome_notes="Sensitive outcome text.")

    for path in ["/interventions", f"/students/{sid}/interventions"]:
        response = client.get(path)
        item = response.json()["items"][0]
        assert set(item) == SUMMARY_KEYS
        assert item["has_outcome_notes"] is True
        for hidden in ("Zelda Synthetic", "Sensitive outcome text.", "department", "GPA"):
            assert hidden not in response.text, (path, hidden)


def test_newest_first_with_deterministic_order(client):
    sid = new_student(client)
    ids = [create(client, sid, description=f"Action {n}")["id"] for n in range(4)]
    items = client.get(f"/students/{sid}/interventions").json()["items"]
    assert [i["id"] for i in items] == ids[::-1]
    times = [i["created_at"] for i in items]
    assert times == sorted(times, reverse=True) and len(set(times)) == 4      # one timestamp per insert


def test_pagination(client):
    sid = new_student(client)
    ids = [create(client, sid)["id"] for _ in range(5)][::-1]
    pages = [client.get(f"/interventions?limit=2&offset={o}").json() for o in (0, 2, 4, 6)]
    assert [[i["id"] for i in p["items"]] for p in pages] == [ids[0:2], ids[2:4], ids[4:5], []]
    assert all(p["total"] == 5 for p in pages)
    assert (pages[1]["limit"], pages[1]["offset"]) == (2, 2)


def test_filters(client):
    a, b = new_student(client, "S-A"), new_student(client, "S-B")
    a1 = create(client, a, priority="High", assigned_to="ADVISOR-01", due_date="2027-01-10")["id"]
    a2 = create(client, a, priority="Low", assigned_to="ADVISOR-02", due_date="2027-02-10")["id"]
    b1 = create(client, b, priority="High", assigned_to="ADVISOR-01")["id"]          # no due date
    patch(client, a2, {"status": "cancelled"})

    def ids(query, path="/interventions"):
        body = client.get(f"{path}?{query}").json()
        assert body["total"] == len(body["items"])
        return {i["id"] for i in body["items"]}

    assert ids("priority=High") == {a1, b1}
    assert ids("status=cancelled") == {a2}
    assert ids("status=planned") == {a1, b1}
    assert ids("assigned_to=ADVISOR-01") == {a1, b1}
    assert ids("assigned_to=%20ADVISOR-01%20") == {a1, b1}            # same trimming as when stored
    assert ids("assigned_to=advisor-01") == set()                     # exact match
    assert ids(f"student_id={b}") == {b1}
    assert ids(f"student_id={uuid.uuid4()}") == set()
    assert ids("due_from=2027-01-10&due_to=2027-01-10") == {a1}       # inclusive
    assert ids("due_from=2027-01-11") == {a2}                         # no due date never matches
    assert ids("due_to=2027-12-31") == {a1, a2}
    assert ids("priority=High&assigned_to=ADVISOR-01&due_to=2027-01-31") == {a1}
    assert ids("status=planned", f"/students/{a}/interventions") == {a1}


def test_empty_history_is_200(client):
    sid = new_student(client)
    assert client.get(f"/students/{sid}/interventions").json() == {"items": [], "total": 0, "limit": 50, "offset": 0}


# ------------------------------------------------------------
# Updating details
# ------------------------------------------------------------

def test_update_details_assign_and_schedule(client, db):
    sid = new_student(client)
    iid = create(client, sid)["id"]

    body = patch(client, iid, {"assigned_to": "ADVISOR-07", "priority": "Critical", "due_date": "2027-03-01",
                               "description": "Mentoring twice a week.", "intervention_type": "mentoring"})
    assert (body["assigned_to"], body["priority"], body["due_date"], body["description"],
            body["intervention_type"], body["status"]) == \
        ("ADVISOR-07", "Critical", "2027-03-01", "Mentoring twice a week.", "mentoring", "planned")

    cleared = patch(client, iid, {"assigned_to": None, "due_date": None})
    assert cleared["assigned_to"] is None and cleared["due_date"] is None
    assert cleared["priority"] == "Critical"                          # fields not sent are unchanged
    assert stored(db, iid).assigned_to is None


# ------------------------------------------------------------
# Lifecycle
# ------------------------------------------------------------

def server_now(db):
    return db.scalar(select(func.clock_timestamp()))


@pytest.mark.parametrize("path", [["completed"], ["in_progress", "completed"]])
def test_completing_sets_completed_at_on_the_server(client, db, path):
    sid = new_student(client)
    iid = create(client, sid)["id"]
    before = server_now(db)
    for status in path:
        body = patch(client, iid, {"status": status, **({"outcome_notes": "Done."} if status == "completed" else {})})
    after = server_now(db)

    assert body["status"] == "completed" and body["outcome_notes"] == "Done."
    completed_at = datetime.fromisoformat(body["completed_at"])
    assert before <= completed_at <= after
    assert stored(db, iid).completed_at == completed_at


@pytest.mark.parametrize("start", ["planned", "in_progress"])
def test_cancelling_leaves_completed_at_empty(client, db, start):
    sid = new_student(client)
    iid = create(client, sid, status=start)["id"]
    body = patch(client, iid, {"status": "cancelled", "outcome_notes": "Student moved course."})
    assert body["status"] == "cancelled" and body["completed_at"] is None
    assert stored(db, iid).completed_at is None


@pytest.mark.parametrize("closed,target", [
    ("completed", "planned"), ("completed", "in_progress"), ("completed", "cancelled"),
    ("cancelled", "planned"), ("cancelled", "in_progress"), ("cancelled", "completed"),
])
def test_closed_interventions_cannot_be_reopened_or_switched(client, db, closed, target):
    sid = new_student(client)
    iid = create(client, sid)["id"]
    before = patch(client, iid, {"status": closed})

    response = client.patch(f"/interventions/{iid}", json={"status": target})
    payload = assert_error(response, 409, "conflict", "status", "invalid_transition")
    assert f"from {closed} to {target}" in payload["message"] and "create a new intervention" in payload["message"]
    assert client.get(f"/interventions/{iid}").json() == before       # nothing changed


def test_in_progress_cannot_go_back_to_planned(client):
    sid = new_student(client)
    iid = create(client, sid, status="in_progress")["id"]
    payload = assert_error(client.patch(f"/interventions/{iid}", json={"status": "planned"}),
                           409, "conflict", "status", "invalid_transition")
    assert "forward only" in payload["message"]


def test_sending_the_current_status_is_not_a_transition(client):
    sid = new_student(client)
    iid = create(client, sid)["id"]
    done = patch(client, iid, {"status": "completed"})
    again = patch(client, iid, {"status": "completed", "outcome_notes": "Follow-up noted."})
    assert again["completed_at"] == done["completed_at"]               # not reset
    assert again["outcome_notes"] == "Follow-up noted."


def test_closed_intervention_keeps_its_details(client, db):
    sid = new_student(client)
    aid = new_assessment(client, sid)
    iid = create(client, sid, outcome_notes="Initial.", assigned_to="ADVISOR-01")["id"]
    before = patch(client, iid, {"status": "completed"})

    for body in [{"description": "Rewritten"}, {"priority": "Low"}, {"assigned_to": None},
                 {"due_date": "2027-01-01"}, {"assessment_id": aid}, {"outcome_notes": None},
                 {"status": "completed", "description": "Rewritten"}]:
        response = client.patch(f"/interventions/{iid}", json=body)
        payload = assert_error(response, 409, "conflict")
        assert {d["type"] for d in payload["detail"]} == {"intervention_closed"}
        assert "only outcome_notes" in payload["message"]
    assert client.get(f"/interventions/{iid}").json() == before

    # The recorded outcome can still be corrected.
    assert patch(client, iid, {"outcome_notes": "Corrected outcome."})["outcome_notes"] == "Corrected outcome."


def test_completion_timestamp_always_matches_status(client, db):
    sid = new_student(client)
    for steps in [[], ["in_progress"], ["completed"], ["in_progress", "cancelled"], ["cancelled"]]:
        iid = create(client, sid)["id"]
        for status in steps:
            patch(client, iid, {"status": status})
    db.expire_all()
    rows = db.scalars(select(Intervention)).all()
    assert len(rows) == 5
    assert all((r.status == "completed") == (r.completed_at is not None) for r in rows)


def test_database_also_enforces_completed_at(db):
    # The rule is not only in the API: PostgreSQL refuses a completed
    # intervention without completed_at, and completed_at on any other status.
    student = Student(student_code="S-DB", name="Test", department="CS", semester="Year 2", enrollment_year=2024)
    db.add(student)
    db.flush()
    for status, completed_at in [("completed", None), ("cancelled", datetime.now(timezone.utc))]:
        db.begin_nested()
        db.add(Intervention(student_id=student.id, intervention_type="t", description="d", priority="Low",
                            status=status, completed_at=completed_at))
        with pytest.raises(IntegrityError, match="ck_interventions_completed_at_matches_status"):
            db.flush()
        db.rollback()


# ------------------------------------------------------------
# Existing endpoints still behave as before
# ------------------------------------------------------------

def test_student_and_assessment_endpoints_still_work(client, db):
    sid = new_student(client)
    aid = new_assessment(client, sid)
    assert count(db) == 0                                             # assessing creates no intervention
    create(client, sid, assessment_id=aid)

    assert client.get(f"/students/{sid}").status_code == 200
    assert client.patch(f"/students/{sid}", json={"semester": "Year 3"}).json()["semester"] == "Year 3"
    assert client.get(f"/students/{sid}/assessments").json()["total"] == 1
    assert client.get(f"/assessments/{aid}").status_code == 200
    assert client.post("/predict", json=EXAMPLE_REQUEST).json()["risk_probability"] == 0.7602

    payload = assert_error(client.delete(f"/students/{sid}"), 409, "conflict")
    assert payload["detail"][0]["type"] == "has_history" and "1 intervention(s)" in payload["message"]


def test_a_student_with_only_interventions_cannot_be_deleted(client):
    sid = new_student(client)
    create(client, sid)
    assert_error(client.delete(f"/students/{sid}"), 409, "conflict", "student_id", "has_history")


# ------------------------------------------------------------
# Transactions, logging, locking (real commits)
# ------------------------------------------------------------

SECRET_DESCRIPTION = "SECRET-DESCRIPTION-4417 family situation"
SECRET_NOTES = "SECRET-NOTES-9902 discussed finances"
SECRET_ADVISOR = "SECRET-ADVISOR-5530"


def test_failed_insert_is_rolled_back_and_logged_without_data(engine, committing, monkeypatch, caplog):
    client, factory = committing
    sid = new_student(client, "PGTEST-ROLLBACK", name="Rollback Synthetic")
    real_new = repository._new_intervention

    def blank_type(student_id, data):
        # A value the database refuses (intervention_type_not_blank), as if
        # validation had missed it.
        return real_new(student_id, {**data, "intervention_type": "   "})

    monkeypatch.setattr(repository, "_new_intervention", blank_type)
    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)
    with caplog.at_level(logging.DEBUG, logger="student_root"):
        response = client.post(f"/students/{sid}/interventions", json={
            **VALID, "description": SECRET_DESCRIPTION, "outcome_notes": SECRET_NOTES,
            "assigned_to": SECRET_ADVISOR})

    assert response.status_code == 500
    assert response.json() == {"error": "internal_error", "message": "An unexpected error occurred.", "detail": []}
    with factory() as session:
        assert session.scalar(select(func.count()).select_from(Intervention)) == 0
    assert engine.pool.checkedout() == 0

    assert "CheckViolation" in caplog.text and "ck_interventions_intervention_type_not_blank" in caplog.text
    assert "POST /students/{student_id}/interventions" in caplog.text       # route template, not the id
    for secret in [SECRET_DESCRIPTION, SECRET_NOTES, SECRET_ADVISOR, "SECRET", "Failing row", "DETAIL",
                   "PGTEST-ROLLBACK", "Rollback Synthetic", sid]:
        assert secret not in caplog.text, secret


def test_failed_update_is_rolled_back_and_logged_without_data(engine, committing, monkeypatch, caplog):
    client, factory = committing
    sid = new_student(client, "PGTEST-UPDFAIL")
    iid = create(client, sid)["id"]
    real_commit = repository._commit

    def corrupt(session, intervention):
        intervention.intervention_type = "   "
        return real_commit(session, intervention)

    monkeypatch.setattr(repository, "_commit", corrupt)
    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)
    with caplog.at_level(logging.DEBUG, logger="student_root"):
        response = client.patch(f"/interventions/{iid}", json={"status": "completed", "outcome_notes": SECRET_NOTES})

    assert response.status_code == 500
    with factory() as session:
        row = session.get(Intervention, uuid.UUID(iid))
        assert (row.status, row.completed_at, row.outcome_notes) == ("planned", None, None)    # nothing changed
    assert "PATCH /interventions/{intervention_id}" in caplog.text
    for secret in [SECRET_NOTES, "SECRET", "Failing row", "DETAIL", iid, sid]:
        assert secret not in caplog.text, secret


def test_committed_intervention_persists(committing):
    client, factory = committing
    sid = new_student(client, "PGTEST-PERSIST")
    iid = create(client, sid)["id"]
    patch(client, iid, {"status": "completed", "outcome_notes": "Done."})
    with factory() as session:
        row = session.get(Intervention, uuid.UUID(iid))
        assert row.status == "completed" and row.completed_at is not None and row.outcome_notes == "Done."


def test_concurrent_status_changes_are_applied_one_after_the_other(committing):
    # The update locks the intervention row: a cancel that arrives while
    # another request is completing it waits, then sees "completed" and is
    # refused, instead of overwriting the completion.
    client, factory = committing
    sid = new_student(client, "PGTEST-RACE")
    iid = uuid.UUID(create(client, sid)["id"])

    completing = factory()
    row = completing.scalars(select(Intervention).where(Intervention.id == iid).with_for_update()).one()
    outcome = {}

    def cancel():
        with factory() as session:
            try:
                repository.update_intervention(session, iid, {"status": "cancelled"})
                outcome["result"] = "cancelled"
            except repository.InvalidTransition as exc:
                outcome["result"] = ("refused", exc.current)

    thread = threading.Thread(target=cancel)
    thread.start()
    time.sleep(0.5)
    assert thread.is_alive(), "the second update did not wait for the first"
    row.status = "completed"
    row.completed_at = func.clock_timestamp()
    completing.commit()
    completing.close()
    thread.join(timeout=10)

    assert outcome["result"] == ("refused", "completed")
    with factory() as session:
        assert session.get(Intervention, iid).status == "completed"


def test_concurrent_delete_waits_for_a_new_intervention_and_then_refuses(committing, monkeypatch):
    # create_intervention locks the student (FOR KEY SHARE) before checking
    # it and keeps the lock until the insert commits. A delete that starts in
    # between must wait, then see the new intervention and refuse (without
    # the lock it would delete the student and the insert would fail).
    from API.db import students as student_repository

    client, factory = committing
    sid = uuid.UUID(new_student(client, "PGTEST-LOCK"))
    outcome, waited = {}, []
    real_new = repository._new_intervention

    def delete():
        with factory() as session:
            try:
                student_repository.delete_student(session, sid)
                outcome["result"] = "deleted"
            except student_repository.StudentHasHistory as exc:
                outcome["result"] = ("refused", exc.interventions)

    thread = threading.Thread(target=delete)

    def start_delete_then_insert(student_id, data):
        thread.start()                               # the student exists and is locked by now
        time.sleep(0.5)
        waited.append(thread.is_alive())
        return real_new(student_id, data)

    monkeypatch.setattr(repository, "_new_intervention", start_delete_then_insert)
    with factory() as session:
        repository.create_intervention(session, sid, dict(VALID))
    thread.join(timeout=10)

    assert waited == [True], "delete did not wait for the intervention being created"
    assert outcome["result"] == ("refused", 1)


def test_sessions_are_returned_to_the_pool(engine, committing):
    client, _ = committing
    sid = new_student(client, "PGTEST-POOL")
    iid = create(client, sid)["id"]
    client.patch(f"/interventions/{iid}", json={"status": "completed"})
    client.patch(f"/interventions/{iid}", json={"status": "planned"})          # 409
    client.post(f"/students/{sid}/interventions", json={**VALID, "assessment_id": str(uuid.uuid4())})   # 422
    client.get(f"/interventions/{uuid.uuid4()}")                               # 404
    assert engine.pool.checkedout() == 0


# ------------------------------------------------------------
# Invisible and control characters (review finding M1)
# ------------------------------------------------------------

def test_invisible_or_control_text_is_never_stored(client, db):
    sid = new_student(client)
    for body in [{"description": "\u200b\u200b"}, {"intervention_type": "a\x1b[31mb\nc"},
                 {"assigned_to": "ADVISOR-01\u200b"}, {"outcome_notes": "\u202eevil"}]:
        response = client.post(f"/students/{sid}/interventions", json={**VALID, **body})
        assert_error(response, 422, "invalid_input", next(iter(body)), "text_characters")
    assert count(db) == 0

    iid = create(client, sid, assigned_to="ADVISOR-01")["id"]
    assert_error(client.patch(f"/interventions/{iid}", json={"assigned_to": "ADVISOR\u00a001"}),
                 422, "invalid_input", "assigned_to", "text_characters")
    assert stored(db, iid).assigned_to == "ADVISOR-01"
    # Surrounding whitespace (including a no-break space) is trimmed as before;
    # only characters inside the value are refused.
    assert patch(client, iid, {"assigned_to": "ADVISOR-01\u00a0"})["assigned_to"] == "ADVISOR-01"
    # The stored value and the filter value follow the same rules, so they match.
    assert client.get("/interventions?assigned_to=ADVISOR-01").json()["total"] == 1


# ------------------------------------------------------------
# Review findings L1 (unchanged fields) and L3 (lock timeout)
# ------------------------------------------------------------

def test_unchanged_fields_are_accepted_on_a_closed_intervention(client):
    # L1: a client may send the whole intervention back; only real changes count.
    sid = new_student(client)
    aid = new_assessment(client, sid)
    iid = create(client, sid, assessment_id=aid, due_date="2027-01-15", outcome_notes="Done.")["id"]
    closed = patch(client, iid, {"status": "completed"})

    editable = {k: closed[k] for k in ("intervention_type", "description", "priority", "status", "assigned_to",
                                       "due_date", "assessment_id", "outcome_notes")}
    assert patch(client, iid, editable) == closed                       # everything as it is: 200, no change
    assert patch(client, iid, {"priority": closed["priority"], "assigned_to": None}) == closed
    # Real changes are still refused, also when sent together with unchanged ones.
    payload = assert_error(client.patch(f"/interventions/{iid}", json={**editable, "priority": "Low"}),
                           409, "conflict")
    assert [d["field"] for d in payload["detail"]] == ["priority"]
    assert_error(client.patch(f"/interventions/{iid}", json={"outcome_notes": None}), 409, "conflict",
                 "outcome_notes", "intervention_closed")
    # ...and the outcome can still be corrected in the same request.
    corrected = patch(client, iid, {**editable, "outcome_notes": "Done, confirmed."})
    assert corrected["outcome_notes"] == "Done, confirmed." and corrected["completed_at"] == closed["completed_at"]


def test_unchanged_fields_are_no_op_on_an_open_intervention(client):
    sid = new_student(client)
    body = create(client, sid, assigned_to="ADVISOR-01")
    assert patch(client, body["id"], {"status": "planned", "assigned_to": "ADVISOR-01", "priority": "High"}) == body


@pytest.fixture
def api_engine(engine, monkeypatch):
    """The API's own engine (database.get_engine) pointed at the test database, with real commits."""

    monkeypatch.setattr(database, "ENV_FILE", database.ML_DIR / "nonexistent.env")
    monkeypatch.setenv("DATABASE_URL", TEST_URL.render_as_string(hide_password=False))   # env only, never logged
    api.app.dependency_overrides.pop(get_db, None)
    database.dispose_engine()
    try:
        yield
    finally:
        database.dispose_engine()
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM students WHERE student_code LIKE 'PGTEST-%'"))


def test_api_connections_have_a_lock_timeout_and_migrations_do_not(api_engine):
    with database.get_engine().connect() as conn:
        assert conn.execute(text("SHOW lock_timeout")).scalar() == "5s"
    migration_engine = database.create_db_engine(TEST_URL)          # what migrations/env.py uses
    try:
        with migration_engine.connect() as conn:
            assert conn.execute(text("SHOW lock_timeout")).scalar() == "0"
    finally:
        migration_engine.dispose()


def test_request_behind_a_stuck_lock_gets_503_instead_of_waiting(api_engine, engine, monkeypatch, caplog):
    # L3: a PATCH queued behind a transaction that holds the row gives up
    # after the lock timeout (shortened here) and answers 503 database_busy with
    # Retry-After, logged as a warning without data (review L1: not an outage).
    monkeypatch.setattr(database, "LOCK_TIMEOUT_MS", 300)
    database.dispose_engine()
    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)
    with TestClient(api.app, raise_server_exceptions=False) as c:
        sid = new_student(c, "PGTEST-LOCKWAIT")
        iid = create(c, sid)["id"]

        holder = engine.connect()
        tx = holder.begin()
        holder.execute(text("SELECT 1 FROM interventions WHERE id = :id FOR UPDATE"), {"id": iid})
        try:
            started = time.monotonic()
            with caplog.at_level(logging.WARNING, logger="student_root"):
                response = c.patch(f"/interventions/{iid}", json={"status": "completed",
                                                                   "outcome_notes": SECRET_NOTES})
            waited = time.monotonic() - started
        finally:
            tx.rollback()
            holder.close()

        payload = assert_error(response, 503, "database_busy")
        assert payload["message"] == api.BUSY_MESSAGE
        assert response.headers["Retry-After"] == "1"                   # ceil(0.3 s)
        assert waited < 3, waited
        assert "LockNotAvailable" in caplog.text and "PATCH /interventions/{intervention_id}" in caplog.text
        records = [r for r in caplog.records if r.name.startswith("student_root") and r.levelno >= logging.WARNING]
        assert [r.levelname for r in records] == ["WARNING"]               # a warning, not an error
        assert "Traceback" not in caplog.text and "Database lock wait timed out" in caplog.text
        for secret in [SECRET_NOTES, "SECRET", iid, sid, "PGTEST-LOCKWAIT"]:
            assert secret not in caplog.text, secret
        # Nothing was changed, and the same request succeeds once the lock is gone.
        assert c.get(f"/interventions/{iid}").json()["status"] == "planned"
        assert patch(c, iid, {"status": "completed"})["status"] == "completed"
    assert database.get_engine().pool.checkedout() == 0


# ------------------------------------------------------------
# Review finding M1 (after L3): the lock timeout keeps connection options
# ------------------------------------------------------------

def settings_of(engine, *names):
    try:
        with engine.connect() as conn:
            return [conn.execute(text(f"SHOW {name}")).scalar() for name in names]
    finally:
        engine.dispose()


def test_lock_timeout_keeps_options_from_the_url():
    url = TEST_URL.update_query_dict({"options": "-c statement_timeout=7000 -c search_path=public"})
    engine = database.install_lock_timeout(database.create_db_engine(url))
    assert settings_of(engine, "statement_timeout", "search_path", "lock_timeout") == ["7s", "public", "5s"]


def test_lock_timeout_keeps_pgoptions(monkeypatch):
    monkeypatch.setenv("PGOPTIONS", "-c statement_timeout=9000")
    engine = database.install_lock_timeout(database.create_db_engine(TEST_URL))
    assert settings_of(engine, "statement_timeout", "lock_timeout") == ["9s", "5s"]


def test_a_configured_lock_timeout_is_not_overridden():
    url = TEST_URL.update_query_dict({"options": "-c lock_timeout=2000"})
    engine = database.install_lock_timeout(database.create_db_engine(url))
    assert settings_of(engine, "lock_timeout") == ["2s"]


def test_lock_timeout_survives_rollback_and_pool_reuse():
    # Set outside any transaction: the pool's rollback on return must not undo it.
    engine = database.install_lock_timeout(database.create_db_engine(TEST_URL, pool_size=1, max_overflow=0))
    try:
        factory = sessionmaker(bind=engine)
        with factory() as session:
            first = session.execute(text("SELECT pg_backend_pid()")).scalar()
            session.rollback()
        with engine.connect() as conn:
            conn.begin()
            conn.rollback()
        with engine.connect() as conn:
            assert conn.execute(text("SELECT pg_backend_pid()")).scalar() == first      # the same connection
            assert conn.execute(text("SHOW lock_timeout")).scalar() == "5s"
    finally:
        engine.dispose()


# ------------------------------------------------------------
# Retryable transaction errors, produced by real PostgreSQL behaviour
# (55P03 is covered by the stuck-lock tests above)
# ------------------------------------------------------------

def wait_for_lock_wait(engine, timeout=5.0):
    """Pid of a backend of this database waiting for a lock (polled on fresh transactions:
    pg_stat_activity is a snapshot within one transaction)."""

    deadline = time.monotonic() + timeout
    with engine.connect() as monitor:
        while time.monotonic() < deadline:
            pid = monitor.execute(text(
                "SELECT pid FROM pg_stat_activity WHERE datname = current_database() "
                "AND wait_event_type = 'Lock' AND pid <> pg_backend_pid() LIMIT 1")).scalar()
            monitor.rollback()
            if pid:
                return pid
            time.sleep(0.05)
    raise AssertionError("no request started waiting for the lock")


def run_in_thread(function):
    result = {}

    def target():
        try:
            result["value"] = function()
        except BaseException as exc:          # surfaced by the caller
            result["error"] = exc

    thread = threading.Thread(target=target)
    thread.start()
    return thread, result


def check_privacy(caplog, response, *secrets):
    for secret in (*secrets, "SECRET", "Failing row", "DETAIL", "SELECT", "UPDATE"):
        assert secret not in caplog.text, secret
        assert secret not in response.text, secret


def assert_unchanged(engine, iid, **expected):
    with engine.connect() as conn:
        row = conn.execute(text("SELECT status, completed_at, outcome_notes, assessment_id, description "
                                "FROM interventions WHERE id = :id"), {"id": iid}).mappings().one()
    for key, value in {"status": "planned", "completed_at": None, "outcome_notes": None, **expected}.items():
        assert row[key] == value, (key, row[key])


def test_deadlock_is_busy_and_rolled_back(api_engine, engine, monkeypatch, caplog):
    # 40P01: the request holds the intervention row and waits for the
    # assessment row (foreign-key check); another transaction holds the
    # assessment and asks for the intervention. PostgreSQL aborts the request.
    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)
    with TestClient(api.app, raise_server_exceptions=False) as c:
        sid = new_student(c, "PGTEST-DEADLOCK")
        aid = new_assessment(c, sid)
        iid = create(c, sid)["id"]

        other = engine.connect()
        tx = other.begin()
        other.execute(text("SET LOCAL lock_timeout = '10s'"))
        other.execute(text("SELECT 1 FROM risk_assessments WHERE id = :id FOR UPDATE"), {"id": aid})
        try:
            with caplog.at_level(logging.WARNING, logger="student_root"):
                thread, result = run_in_thread(lambda: c.patch(
                    f"/interventions/{iid}", json={"assessment_id": aid, "outcome_notes": SECRET_NOTES}))
                wait_for_lock_wait(engine)
                # Closes the cycle; the request, waiting longer, is the one aborted.
                other.execute(text("SELECT 1 FROM interventions WHERE id = :id FOR UPDATE"), {"id": iid})
                thread.join(timeout=15)
        finally:
            tx.rollback()
            other.close()

    assert "error" not in result, result.get("error")
    response = result["value"]
    payload = assert_error(response, 503, "database_busy")
    assert payload["message"] == api.BUSY_MESSAGE and response.headers["Retry-After"] == "5"
    assert "DeadlockDetected" in caplog.text and "sqlstate=40P01" in caplog.text
    assert "Database deadlock detected" in caplog.text and "Traceback" not in caplog.text
    check_privacy(caplog, response, SECRET_NOTES, iid, aid, sid, "PGTEST-DEADLOCK")
    assert_unchanged(engine, iid, assessment_id=None)                  # rolled back: nothing linked or noted
    assert database.get_engine().pool.checkedout() == 0


def test_serialization_failure_is_busy_and_rolled_back(api_engine, engine, monkeypatch, caplog):
    # 40001: the app runs at READ COMMITTED, where this cannot happen, so this
    # test runs the API's session at REPEATABLE READ. The PATCH waits for a row
    # that a concurrent transaction then changes and commits; PostgreSQL
    # refuses the PATCH ("could not serialize access due to concurrent update").
    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)
    rr_engine = database.install_lock_timeout(
        database.create_db_engine(TEST_URL, isolation_level="REPEATABLE READ"))
    rr_factory = sessionmaker(bind=rr_engine, expire_on_commit=False)

    def session_factory():
        return rr_factory

    session_factory.cache_clear = lambda: None
    monkeypatch.setattr(database, "get_session_factory", session_factory)
    try:
        with TestClient(api.app, raise_server_exceptions=False) as c:
            sid = new_student(c, "PGTEST-SERIAL")
            iid = create(c, sid)["id"]

            other = engine.connect()
            tx = other.begin()
            other.execute(text("UPDATE interventions SET description = 'Changed elsewhere' WHERE id = :id"),
                          {"id": iid})
            try:
                with caplog.at_level(logging.WARNING, logger="student_root"):
                    thread, result = run_in_thread(lambda: c.patch(
                        f"/interventions/{iid}", json={"status": "completed", "outcome_notes": SECRET_NOTES}))
                    wait_for_lock_wait(engine)
                    tx.commit()                         # the concurrent change wins
                    thread.join(timeout=15)
            finally:
                if tx.is_active:
                    tx.rollback()
                other.close()
        assert rr_engine.pool.checkedout() == 0
    finally:
        rr_engine.dispose()

    assert "error" not in result, result.get("error")
    response = result["value"]
    payload = assert_error(response, 503, "database_busy")
    assert payload["message"] == api.BUSY_MESSAGE and response.headers["Retry-After"] == "5"
    assert "SerializationFailure" in caplog.text and "sqlstate=40001" in caplog.text
    assert "Database serialization failure" in caplog.text
    check_privacy(caplog, response, SECRET_NOTES, iid, sid, "PGTEST-SERIAL", "Changed elsewhere")
    # The concurrent change stands; the refused PATCH changed nothing.
    assert_unchanged(engine, iid, description="Changed elsewhere")


def test_statement_timeout_is_cancelled_not_busy(api_engine, engine, monkeypatch, caplog):
    # 57014: an operator's statement_timeout (kept from DATABASE_URL) cancels
    # the PATCH while it waits for a row lock, before the 5 s lock timeout.
    url = TEST_URL.update_query_dict({"options": "-c statement_timeout=300"})
    monkeypatch.setenv("DATABASE_URL", url.render_as_string(hide_password=False))
    database.dispose_engine()
    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)
    with database.get_engine().connect() as conn:
        assert conn.execute(text("SHOW statement_timeout")).scalar() == "300ms"

    with TestClient(api.app, raise_server_exceptions=False) as c:
        sid = new_student(c, "PGTEST-CANCEL")
        iid = create(c, sid)["id"]

        other = engine.connect()
        tx = other.begin()
        other.execute(text("SELECT 1 FROM interventions WHERE id = :id FOR UPDATE"), {"id": iid})
        try:
            with caplog.at_level(logging.WARNING, logger="student_root"):
                response = c.patch(f"/interventions/{iid}", json={"status": "completed",
                                                                   "outcome_notes": SECRET_NOTES})
        finally:
            tx.rollback()
            other.close()

        payload = assert_error(response, 503, "database_cancelled")
        assert payload["message"] == api.CANCELLED_MESSAGE
        assert "busy" not in payload["message"] and "lock" not in payload["message"]
        assert "Retry-After" not in response.headers
        assert "QueryCanceled" in caplog.text and "sqlstate=57014" in caplog.text
        assert "Database statement cancelled" in caplog.text
        records = [r for r in caplog.records if r.name.startswith("student_root") and r.levelno >= logging.WARNING]
        assert [r.levelname for r in records] == ["WARNING"]
        check_privacy(caplog, response, SECRET_NOTES, iid, sid, "PGTEST-CANCEL")
        assert_unchanged(engine, iid)
        assert patch(c, iid, {"status": "completed"})["status"] == "completed"       # works once free


def test_terminated_connection_is_still_an_outage(api_engine, engine, monkeypatch, caplog):
    # Unchanged behaviour: the server ends the request's connection
    # (pg_terminate_backend, as on a shutdown or an administrator's kill):
    # 503 database_unavailable, logged as an ERROR, no Retry-After.
    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)
    with TestClient(api.app, raise_server_exceptions=False) as c:
        sid = new_student(c, "PGTEST-KILL")
        iid = create(c, sid)["id"]

        other = engine.connect()
        tx = other.begin()
        other.execute(text("SELECT 1 FROM interventions WHERE id = :id FOR UPDATE"), {"id": iid})
        try:
            with caplog.at_level(logging.WARNING, logger="student_root"):
                thread, result = run_in_thread(lambda: c.patch(
                    f"/interventions/{iid}", json={"status": "completed", "outcome_notes": SECRET_NOTES}))
                pid = wait_for_lock_wait(engine)
                with engine.connect() as admin:
                    assert admin.execute(text("SELECT pg_terminate_backend(:pid)"), {"pid": pid}).scalar()
                thread.join(timeout=15)
        finally:
            tx.rollback()
            other.close()

        assert "error" not in result, result.get("error")
        response = result["value"]
        assert_error(response, 503, "database_unavailable")
        assert "Retry-After" not in response.headers
        assert "Database unavailable" in caplog.text
        assert [r.levelname for r in caplog.records
                if r.name.startswith("student_root") and r.levelno >= logging.WARNING] == ["ERROR"]
        check_privacy(caplog, response, SECRET_NOTES, iid, sid, "PGTEST-KILL")
        assert_unchanged(engine, iid)
        # The pool replaces the dead connection; the next request works.
        assert patch(c, iid, {"status": "completed"})["status"] == "completed"
