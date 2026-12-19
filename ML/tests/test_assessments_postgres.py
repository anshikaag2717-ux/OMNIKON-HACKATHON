"""
Risk assessments against real PostgreSQL (M3 Stage 3).

Most tests run the API with get_db overridden to a session inside an outer
transaction that is rolled back afterwards. Tests of commits, rollback,
logging and locking use the real get_db with real commits and delete their
own rows (student codes starting with "PGTEST-"; assessments go with them).

Every result checked here comes from the real model through the API; the
only rows written directly are a few marked model versions used to test the
model_version filter.

Needs TEST_DATABASE_URL (see pg_support.py); skipped with the reason shown
otherwise.
"""

import logging
import threading
import time
import uuid
from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.orm import sessionmaker

from API import main as api
from API.db import Intervention, RiskAssessment, Student
from API.db import assessments as repository
from API.db import database
from API.db import students as student_repository
from API.db.database import get_db
from API.schemas import ASSESSMENT_NOTE, EXAMPLE_REQUEST, PredictionResponse
from model_service import load_artifacts

import pg_support


pytestmark = pytest.mark.postgres

TEST_URL = pg_support.require_test_database()
ERROR_KEYS = {"error", "message", "detail"}

HIGH = dict(EXAMPLE_REQUEST)                                               # 0.7602, High
MEDIUM = {**EXAMPLE_REQUEST, "GPA": 2.2, "Attendance_Rate": 70, "Stress_Index": 6, "Assignment_Delay_Days": 4}
LOW = {**EXAMPLE_REQUEST, "GPA": 3.8, "Attendance_Rate": 95, "Stress_Index": 2, "Assignment_Delay_Days": 0,
       "Study_Hours_per_Day": 6, "Internet_Access": "Yes", "Scholarship": "Yes", "Semester": "Year 1"}
READ_KEYS = {"id", "student_id", "student_code", "model_version", "risk_probability", "relative_risk_percentile",
             "risk_level", "contributing_factors", "recommendations", "assessment_date"}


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
    """The real get_db with real commits; PGTEST- students (and their assessments) are deleted afterwards."""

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


@pytest.fixture
def model_calls(monkeypatch):
    model = load_artifacts().model
    original = model.predict_proba
    calls = []

    def counting(X):
        calls.append(len(X))
        return original(X)

    monkeypatch.setattr(model, "predict_proba", counting)
    return calls


def new_student(client, code="S-0001"):
    response = client.post("/students", json={"student_code": code, "name": "Test Student", "department": "CS",
                                              "semester": "Year 2", "enrollment_year": 2024})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def assess(client, student_id, inputs=HIGH, expected_level=None):
    response = client.post(f"/students/{student_id}/assess", json=inputs)
    assert response.status_code == 201, response.text
    body = response.json()
    if expected_level:
        assert body["risk_level"] == expected_level, (expected_level, body["risk_probability"])
    return body


def assert_error(response, status, error):
    assert response.status_code == status, response.text
    payload = response.json()
    assert set(payload) == ERROR_KEYS and payload["error"] == error
    for word in ("psycopg", "IntegrityError", "Traceback", "INSERT", "risk_assessments"):
        assert word not in response.text, word
    return payload


def count(db, model):
    return db.scalar(select(func.count()).select_from(model))


# ------------------------------------------------------------
# Creating an assessment
# ------------------------------------------------------------

def test_assessment_is_created_from_the_model_output(client, db, model_calls):
    sid = new_student(client)
    predicted = client.post("/predict", json=HIGH).json()
    model_calls.clear()

    response = client.post(f"/students/{sid}/assess", json=HIGH)

    assert response.status_code == 201, response.text
    assert model_calls == [1]                                    # the model ran exactly once
    body = response.json()
    assert response.headers["Location"] == f"/assessments/{body['assessment_id']}"
    # The prediction part is exactly what /predict returns for the same inputs.
    assert {k: body[k] for k in PredictionResponse.model_fields} == predicted
    assert body["student_id"] == sid and body["assessment_note"] == ASSESSMENT_NOTE
    assert datetime.fromisoformat(body["assessment_date"]).tzinfo is not None


def test_stored_record_matches_the_returned_result(client, db):
    sid = new_student(client)
    body = assess(client, sid, HIGH, "High")

    row = db.get(RiskAssessment, uuid.UUID(body["assessment_id"]))
    assert row.student_id == uuid.UUID(sid)
    assert row.model_version == body["model_version"] == load_artifacts().version == "2.0.0"
    assert row.risk_probability == body["risk_probability"] == 0.7602
    assert row.relative_risk_percentile == body["relative_risk_percentile"]
    assert row.risk_probability != row.relative_risk_percentile / 100        # stored separately, not derived
    assert row.risk_level == body["risk_level"]
    assert row.contributing_factors == body["risk_factors"] + body["risk_reducing_factors"]
    assert {f["effect"] for f in row.contributing_factors} == {"increases risk", "reduces risk"}
    assert row.recommendations == body["recommendations"] and row.recommendations
    assert row.assessment_date.isoformat() == datetime.fromisoformat(body["assessment_date"]).isoformat()


def test_read_back_returns_the_snapshot_without_name_or_department(client):
    sid = new_student(client, "s-0001")
    body = assess(client, sid)

    stored = client.get(f"/assessments/{body['assessment_id']}")
    assert stored.status_code == 200
    data = stored.json()
    assert set(data) == READ_KEYS | {"assessment_note"}
    assert "name" not in data and "Test Student" not in stored.text
    assert data["student_code"] == "S-0001" and data["student_id"] == sid
    for key in ("model_version", "risk_probability", "relative_risk_percentile", "risk_level", "recommendations"):
        assert data[key] == body[key], key
    assert data["contributing_factors"] == body["risk_factors"] + body["risk_reducing_factors"]


def test_missing_optional_inputs_are_imputed_and_stored(client, db):
    sid = new_student(client)
    optional = ["Family_Income", "Study_Hours_per_Day", "Stress_Index", "Parental_Education"]
    inputs = {k: v for k, v in HIGH.items() if k not in optional}

    body = assess(client, sid, inputs)
    assert sorted(body["imputed_inputs"]) == sorted(optional)
    row = db.get(RiskAssessment, uuid.UUID(body["assessment_id"]))
    assert row.risk_probability == body["risk_probability"]
    # Imputed values are never presented as the student's own (README: stored factors).
    assert not {f["feature"] for f in row.contributing_factors} & set(optional)


def test_stored_factors_quote_the_submitted_values(client, db):
    # Documented in the README ("The factors contain some of the submitted
    # values"): the stored explanation is not free of student data.
    sid = new_student(client)
    body = assess(client, sid, MEDIUM, "Medium")
    row = db.get(RiskAssessment, uuid.UUID(body["assessment_id"]))
    by_feature = {f["feature"]: f for f in row.contributing_factors}

    assert "(70%)" in by_feature["Attendance_Rate"]["detail"]            # MEDIUM's attendance
    categorical = set(load_artifacts().categorical)
    listed = [f for f in row.contributing_factors if f["feature"] in categorical]
    assert listed                                                        # the check below is not empty
    for factor in listed:
        assert factor["direction"] == MEDIUM[factor["feature"]], factor["feature"]
    assert len(body["risk_factors"]) <= 5 and len(body["risk_reducing_factors"]) <= 5
    # Read back through the API, the same values are returned.
    read = client.get(f"/assessments/{body['assessment_id']}").json()
    assert read["contributing_factors"] == row.contributing_factors


def test_missing_student_is_404_and_the_model_does_not_run(client, db, model_calls):
    response = client.post(f"/students/{uuid.uuid4()}/assess", json=HIGH)
    payload = assert_error(response, 404, "not_found")
    assert payload["detail"][0]["field"] == "student_id"
    assert model_calls == [] and count(db, RiskAssessment) == 0


@pytest.mark.parametrize("changes", [{"GPA": 9}, {"Semester": "Year 9"}, {"Age": "20"}])
def test_invalid_inputs_store_nothing(client, db, model_calls, changes):
    sid = new_student(client)
    assert client.post(f"/students/{sid}/assess", json={**HIGH, **changes}).status_code == 422
    assert model_calls == [] and count(db, RiskAssessment) == 0


def test_assessment_does_not_create_interventions(client, db):
    sid = new_student(client)
    for inputs in (HIGH, MEDIUM, LOW):
        assess(client, sid, inputs)
    assert count(db, Intervention) == 0


def test_predict_does_not_store_anything(client, db):
    assert client.post("/predict", json=HIGH).status_code == 200
    assert count(db, RiskAssessment) == 0


# ------------------------------------------------------------
# History: new records, ordering, pagination, filters
# ------------------------------------------------------------

def test_every_assessment_is_a_new_record_and_earlier_ones_never_change(client, db):
    sid = new_student(client)
    first = assess(client, sid, HIGH, "High")
    first_stored = client.get(f"/assessments/{first['assessment_id']}").json()

    second = assess(client, sid, LOW, "Low")
    third = assess(client, sid, HIGH, "High")           # same inputs again: still a new record

    ids = {first["assessment_id"], second["assessment_id"], third["assessment_id"]}
    assert len(ids) == 3 and count(db, RiskAssessment) == 3
    assert client.get(f"/assessments/{first['assessment_id']}").json() == first_stored


def test_history_is_newest_first(client):
    sid = new_student(client)
    made = [assess(client, sid, inputs)["assessment_id"] for inputs in (HIGH, MEDIUM, LOW, HIGH)]

    items = client.get(f"/students/{sid}/assessments").json()["items"]
    assert [i["id"] for i in items] == list(reversed(made))
    dates = [datetime.fromisoformat(i["assessment_date"]) for i in items]
    assert dates == sorted(dates, reverse=True) and len(set(dates)) == len(dates)


def test_history_pagination(client):
    sid = new_student(client)
    made = [assess(client, sid)["assessment_id"] for _ in range(5)]
    newest_first = list(reversed(made))

    pages = [client.get(f"/students/{sid}/assessments?limit=2&offset={o}").json() for o in (0, 2, 4)]
    assert [p["total"] for p in pages] == [5, 5, 5]
    assert [i["id"] for p in pages for i in p["items"]] == newest_first
    assert pages[0]["limit"] == 2 and pages[1]["offset"] == 2
    assert client.get(f"/students/{sid}/assessments?offset=5").json()["items"] == []


def test_risk_level_filter(client):
    sid = new_student(client)
    levels = {"High": [], "Medium": [], "Low": []}
    for inputs, level in ((HIGH, "High"), (MEDIUM, "Medium"), (LOW, "Low"), (HIGH, "High")):
        levels[level].append(assess(client, sid, inputs, level)["assessment_id"])

    for level, ids in levels.items():
        for path in (f"/students/{sid}/assessments", "/assessments"):
            page = client.get(f"{path}?risk_level={level}").json()
            assert page["total"] == len(ids), (path, level)
            assert {i["id"] for i in page["items"]} == set(ids)
            assert {i["risk_level"] for i in page["items"]} == {level}


def test_model_version_filter(client, db):
    sid = new_student(client)
    current = assess(client, sid)
    # A record from another (fictional, clearly marked) model version, written directly.
    other = RiskAssessment(student_id=uuid.UUID(sid), model_version="0.0.0-test", risk_probability=0.5,
                           relative_risk_percentile=50.0, risk_level="Medium")
    db.add(other)
    db.flush()

    for path in (f"/students/{sid}/assessments", "/assessments"):
        mine = client.get(f"{path}?model_version=2.0.0").json()
        assert [i["id"] for i in mine["items"]] == [current["assessment_id"]]
        marked = client.get(f"{path}?model_version=%200.0.0-test%20").json()      # trimmed
        assert [i["id"] for i in marked["items"]] == [str(other.id)]
        assert client.get(f"{path}?model_version=9.9.9").json()["total"] == 0
        both = client.get(f"{path}?model_version=0.0.0-test&risk_level=High").json()
        assert both["total"] == 0


def test_all_assessments_list_carries_student_identifiers_only(client):
    a, b = new_student(client, "S-A"), new_student(client, "S-B")
    assess(client, a)
    assess(client, b, LOW)

    page = client.get("/assessments").json()
    assert page["total"] == 2 and page["assessment_note"] == ASSESSMENT_NOTE
    assert {(i["student_id"], i["student_code"]) for i in page["items"]} == {(a, "S-A"), (b, "S-B")}
    for item in page["items"]:
        assert set(item) == READ_KEYS
    assert "Test Student" not in str(page)


# ------------------------------------------------------------
# 404s and student boundaries
# ------------------------------------------------------------

def test_missing_assessment_is_404(client):
    payload = assert_error(client.get(f"/assessments/{uuid.uuid4()}"), 404, "not_found")
    assert payload["detail"][0]["field"] == "assessment_id"


def test_history_of_missing_student_is_404_and_empty_history_is_200(client):
    assert_error(client.get(f"/students/{uuid.uuid4()}/assessments"), 404, "not_found")
    sid = new_student(client)
    page = client.get(f"/students/{sid}/assessments").json()
    assert page["items"] == [] and page["total"] == 0


def test_assessments_stay_with_their_own_student(client, db):
    a, b = new_student(client, "S-A"), new_student(client, "S-B")
    made_for_a = assess(client, a)["assessment_id"]

    # The body cannot redirect the assessment to another student.
    response = client.post(f"/students/{a}/assess", json={**HIGH, "student_id": b})
    assert response.status_code == 422

    assert [i["id"] for i in client.get(f"/students/{a}/assessments").json()["items"]] == [made_for_a]
    assert client.get(f"/students/{b}/assessments").json()["total"] == 0
    assert db.get(RiskAssessment, uuid.UUID(made_for_a)).student_id == uuid.UUID(a)
    assert count(db, RiskAssessment) == 1


def test_deleting_an_assessed_student_is_refused(client):
    sid = new_student(client)
    assess(client, sid)
    payload = assert_error(client.delete(f"/students/{sid}"), 409, "conflict")
    assert payload["detail"][0]["type"] == "has_history"


# ------------------------------------------------------------
# Transactions, logging, locking (real commits)
# ------------------------------------------------------------

def test_result_is_saved_only_when_committed(engine, committing, monkeypatch, caplog):
    # A result PostgreSQL refuses (probability out of range) must not be
    # reported as a prediction, must leave no row, and must be logged
    # without its content.
    client, factory = committing
    sid = new_student(client, "PGTEST-ROLLBACK")
    returned = {}
    real_assess = api.assess_student

    def out_of_range(inputs):
        result = real_assess(inputs)
        returned.update(result)
        return {**result, "risk_probability": 1.5}

    monkeypatch.setattr(api, "assess_student", out_of_range)
    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)
    with caplog.at_level(logging.ERROR, logger="student_root"):
        response = client.post(f"/students/{sid}/assess", json=HIGH)

    assert response.status_code == 500
    assert response.json() == {"error": "internal_error", "message": "An unexpected error occurred.", "detail": []}
    with factory() as session:
        assert session.scalar(select(func.count()).select_from(RiskAssessment)) == 0
    assert engine.pool.checkedout() == 0
    # Logged as a summary, without the row PostgreSQL quotes in its error text.
    assert "CheckViolation" in caplog.text and "ck_risk_assessments_risk_probability_range" in caplog.text
    assert "POST /students/{student_id}/assess" in caplog.text       # route template, not the student's id
    for secret in ["Failing row", "DETAIL", "PGTEST-ROLLBACK", sid]:
        assert secret not in caplog.text, secret
    for factor in returned["risk_factors"] + returned["risk_reducing_factors"]:
        assert factor["detail"] not in caplog.text
    for rec in returned["recommendations"]:
        assert rec["description"] not in caplog.text


def test_committed_assessment_persists(committing):
    client, factory = committing
    sid = new_student(client, "PGTEST-PERSIST")
    first = assess(client, sid)
    second = assess(client, sid, LOW)
    with factory() as session:
        stored = session.scalars(select(RiskAssessment).where(RiskAssessment.student_id == uuid.UUID(sid))
                                 .order_by(RiskAssessment.assessment_date)).all()
        assert [str(r.id) for r in stored] == [first["assessment_id"], second["assessment_id"]]
        assert stored[0].assessment_date < stored[1].assessment_date


def test_concurrent_delete_waits_for_an_assessment_and_then_refuses(engine, committing):
    # An assessment in progress holds FOR KEY SHARE on the student row, so a
    # delete waits, then sees the new history and refuses.
    client, factory = committing
    sid = uuid.UUID(new_student(client, "PGTEST-LOCK"))
    result = api.assess_student(HIGH)

    assessing = factory()
    repository.lock_student(assessing, sid)
    outcome = {}

    def delete():
        with factory() as session:
            try:
                student_repository.delete_student(session, sid)
                outcome["result"] = "deleted"
            except student_repository.StudentHasHistory as exc:
                outcome["result"] = ("refused", exc.assessments)

    thread = threading.Thread(target=delete)
    thread.start()
    time.sleep(0.5)
    assert thread.is_alive(), "delete did not wait for the assessment in progress"
    repository.create_assessment(assessing, sid, result)          # commits, releasing the lock
    assessing.close()
    thread.join(timeout=10)

    assert outcome["result"] == ("refused", 1)


def test_assessment_lock_does_not_block_student_updates(engine, committing):
    client, factory = committing
    sid = uuid.UUID(new_student(client, "PGTEST-UPDATE"))
    assessing = factory()
    repository.lock_student(assessing, sid)
    try:
        with factory() as session:
            session.execute(text("SET LOCAL lock_timeout = '2s'"))
            student_repository.update_student(session, sid, {"name": "Renamed"})   # would time out if blocked
    finally:
        assessing.rollback()
        assessing.close()
    assert engine.pool.checkedout() == 0


def test_sessions_are_returned_to_the_pool(engine, committing):
    client, _ = committing
    sid = new_student(client, "PGTEST-POOL")
    body = assess(client, sid)
    client.post(f"/students/{uuid.uuid4()}/assess", json=HIGH)          # 404
    client.post(f"/students/{sid}/assess", json={**HIGH, "GPA": 9})    # 422
    client.get(f"/students/{sid}/assessments?risk_level=High")
    client.get("/assessments?limit=1")
    client.get(f"/assessments/{body['assessment_id']}")
    client.get(f"/assessments/{uuid.uuid4()}")                           # 404
    assert engine.pool.checkedout() == 0
