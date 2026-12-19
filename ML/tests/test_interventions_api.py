"""
Intervention endpoint checks that need NO database server (M3 Stage 4):
request validation (422) before the database is used, UUID validation,
unknown fields, string limits, status/priority values, dates, the database
being unavailable (503) and the API contract. A stub session fails the test
if a request reaches the database.

Behaviour against real PostgreSQL: test_interventions_postgres.py.
"""

import pytest
from fastapi.testclient import TestClient

from API import main as api
from API.db import database
from API.db.database import get_db
from API.db.models import INTERVENTION_PRIORITIES, INTERVENTION_STATUSES
from API.schemas import (
    INTERVENTION_DESCRIPTION_MAX,
    INTERVENTION_NOTES_MAX,
    InterventionDetail,
    InterventionSummary,
)


ID = "3f1c3c4e-8f0e-4c55-9b38-6a1e7f6c2d11"
ERROR_KEYS = {"error", "message", "detail"}
VALID = {"intervention_type": "academic_support", "description": "Weekly mentoring.", "priority": "High"}
SECRET = "SECRET-NOTE-7731"


class UnusedSession:
    """Fails the test if a route touches the database."""

    def __getattr__(self, name):
        raise AssertionError(f"database used for an invalid request (session.{name})")


@pytest.fixture
def client():
    def stub_db():
        yield UnusedSession()

    api.app.dependency_overrides[get_db] = stub_db
    try:
        with TestClient(api.app, raise_server_exceptions=False) as c:
            yield c
    finally:
        api.app.dependency_overrides.pop(get_db, None)


def assert_422(response, field, error_type=None):
    assert response.status_code == 422, response.text
    payload = response.json()
    assert set(payload) == ERROR_KEYS and payload["error"] == "invalid_input"
    details = {d["field"]: d for d in payload["detail"]}
    assert field in details, payload
    if error_type:
        assert details[field]["type"] == error_type, details[field]
    return payload


def create(client, **changes):
    body = {k: v for k, v in {**VALID, **changes}.items() if v is not ...}
    return client.post(f"/students/{ID}/interventions", json=body)


def patch(client, body):
    return client.patch(f"/interventions/{ID}", json=body)


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

@pytest.mark.parametrize("method,path,field", [
    ("post", "/students/123/interventions", "student_id"),
    ("get", "/students/not-a-uuid/interventions", "student_id"),
    ("get", "/interventions/123", "intervention_id"),
    ("patch", "/interventions/123", "intervention_id"),
])
def test_invalid_uuid_in_path_is_422(client, method, path, field):
    kwargs = {"json": VALID if method == "post" else {"status": "completed"}} if method != "get" else {}
    assert_422(getattr(client, method)(path, **kwargs), field, "uuid_parsing")


# ------------------------------------------------------------
# Creating: validation
# ------------------------------------------------------------

@pytest.mark.parametrize("field", ["intervention_type", "description", "priority"])
def test_required_fields(client, field):
    assert_422(create(client, **{field: ...}), field, "missing")


@pytest.mark.parametrize("field", ["intervention_type", "description", "assigned_to", "outcome_notes"])
@pytest.mark.parametrize("blank", ["", "   ", "\n\t "])
def test_blank_text_is_rejected(client, field, blank):
    assert_422(create(client, **{field: blank}), field, "string_too_short")


@pytest.mark.parametrize("field,limit", [
    ("intervention_type", 50), ("assigned_to", 200),
    ("description", INTERVENTION_DESCRIPTION_MAX), ("outcome_notes", INTERVENTION_NOTES_MAX),
])
def test_length_limits(client, field, limit):
    assert_422(create(client, **{field: "x" * (limit + 1)}), field, "string_too_long")


@pytest.mark.parametrize("field", ["intervention_type", "description", "assigned_to", "outcome_notes"])
def test_nul_and_non_strings_are_rejected(client, field):
    assert_422(create(client, **{field: "a\x00b"}), field)
    assert_422(create(client, **{field: 123}), field, "string_type")


@pytest.mark.parametrize("priority", ["high", "Urgent", "", None, 1])
def test_invalid_priority_is_422(client, priority):
    assert_422(create(client, priority=priority), "priority")


@pytest.mark.parametrize("status", ["completed", "cancelled", "done", "Planned", None])
def test_new_interventions_start_open(client, status):
    # completed_at must come from the server, so an intervention cannot be created completed.
    assert_422(create(client, status=status), "status")


@pytest.mark.parametrize("due", ["2027-13-01", "15/01/2027", "2027-1-5", 1735689600, "1735689600",
                                 "2027-01-15T10:00:00", "1899-12-31", "2101-01-01"])
def test_invalid_due_date_is_422(client, due):
    assert_422(create(client, due_date=due), "due_date")


@pytest.mark.parametrize("extra", [
    {"student_id": ID}, {"completed_at": "2026-12-19T10:00:00Z"}, {"id": ID}, {"created_at": "2026-01-01"},
    {"student_name": "Test"}, {"GPA": 2.0},
])
def test_unknown_fields_are_rejected(client, extra):
    payload = assert_422(create(client, **extra), next(iter(extra)), "extra_forbidden")
    assert payload["detail"][0]["message"].startswith("Unknown field")


def test_invalid_assessment_id_is_422(client):
    assert_422(create(client, assessment_id="not-a-uuid"), "assessment_id", "uuid_parsing")


def test_errors_do_not_echo_submitted_text(client):
    response = create(client, description=SECRET + "x" * INTERVENTION_DESCRIPTION_MAX,
                      outcome_notes=SECRET, priority="nope", assigned_to=SECRET + "\x00")
    assert response.status_code == 422
    assert SECRET not in response.text


# ------------------------------------------------------------
# Updating: validation
# ------------------------------------------------------------

def test_empty_update_is_422(client):
    response = patch(client, {})
    assert response.status_code == 422 and "at least one field" in response.text


@pytest.mark.parametrize("field", ["intervention_type", "description", "priority", "status"])
def test_required_fields_cannot_be_nulled(client, field):
    assert_422(patch(client, {field: None}), field)


@pytest.mark.parametrize("body,field", [
    ({"status": "done"}, "status"), ({"priority": "urgent"}, "priority"), ({"description": " "}, "description"),
    ({"outcome_notes": ""}, "outcome_notes"), ({"due_date": "tomorrow"}, "due_date"),
    ({"completed_at": "2026-12-19T10:00:00Z"}, "completed_at"), ({"student_id": ID}, "student_id"),
    ({"assessment_id": "x"}, "assessment_id"),
])
def test_invalid_updates_are_422(client, body, field):
    assert_422(patch(client, body), field)


# ------------------------------------------------------------
# Lists: query parameters
# ------------------------------------------------------------

@pytest.mark.parametrize("path", ["/interventions", f"/students/{ID}/interventions"])
@pytest.mark.parametrize("query,field", [
    ("limit=0", "limit"), ("limit=201", "limit"), ("offset=-1", "offset"),
    (f"offset={2**63}", "offset"), ("status=done", "status"), ("priority=high", "priority"),
    ("due_from=2027-02-30", "due_from"), ("due_to=soon", "due_to"), ("assigned_to=%20", "assigned_to"),
    ("assigned_to=a%00b", "assigned_to"), ("name=x", "name"),
])
def test_invalid_list_parameters_are_422(client, path, query, field):
    assert_422(client.get(f"{path}?{query}"), field)


def test_due_range_must_be_ordered(client):
    response = client.get("/interventions?due_from=2027-02-01&due_to=2027-01-01")
    assert response.status_code == 422 and "due_from must not be after due_to" in response.text


def test_student_filter_only_on_the_all_list(client):
    assert_422(client.get("/interventions?student_id=x"), "student_id", "uuid_parsing")
    assert_422(client.get(f"/students/{ID}/interventions?student_id={ID}"), "student_id", "extra_forbidden")


# ------------------------------------------------------------
# Database unavailable, contract
# ------------------------------------------------------------

@pytest.fixture
def real_db_dependency(monkeypatch):
    api.app.dependency_overrides.pop(get_db, None)
    monkeypatch.setattr(database, "ENV_FILE", database.ML_DIR / "nonexistent.env")
    database.dispose_engine()
    yield
    database.dispose_engine()


@pytest.mark.parametrize("method,path", [
    ("post", f"/students/{ID}/interventions"), ("get", f"/students/{ID}/interventions"),
    ("get", "/interventions"), ("get", f"/interventions/{ID}"), ("patch", f"/interventions/{ID}"),
])
def test_database_not_configured_is_503(real_db_dependency, monkeypatch, method, path):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with TestClient(api.app, raise_server_exceptions=False) as c:
        kwargs = {"json": VALID if method == "post" else {"status": "completed"}} if method != "get" else {}
        response = getattr(c, method)(path, **kwargs)
    assert response.status_code == 503 and response.json()["error"] == "database_unavailable"


def test_list_items_carry_no_names_inputs_or_notes():
    fields = set(InterventionSummary.model_fields)
    assert {"outcome_notes", "name", "department", "semester", "enrollment_year"}.isdisjoint(fields)
    assert {"student_id", "student_code", "has_outcome_notes"} <= fields
    assert set(InterventionDetail.model_fields) - fields == {"outcome_notes"}


def test_allowed_values_come_from_the_database_model():
    assert INTERVENTION_STATUSES == ("planned", "in_progress", "completed", "cancelled")
    assert INTERVENTION_PRIORITIES == ("Critical", "High", "Medium", "Low")


def test_openapi_documents_intervention_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert set(paths["/students/{student_id}/interventions"]) == {"post", "get"}
    assert set(paths["/interventions"]) == {"get"}
    assert set(paths["/interventions/{intervention_id}"]) == {"get", "patch"}
    assert "409" in paths["/interventions/{intervention_id}"]["patch"]["responses"]
