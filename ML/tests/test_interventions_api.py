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


# ------------------------------------------------------------
# Invisible and control characters (review finding M1)
# ------------------------------------------------------------
# Trimming removes only whitespace, so these rules stop values that look
# blank, or look like another value, from being stored.

LABELS = ["intervention_type", "assigned_to"]
TEXTS = ["description", "outcome_notes"]
HIDDEN_ANYWHERE = [
    "\u200b",        # zero-width space (Cf)
    "\ufeff",        # byte order mark / zero-width no-break space (Cf)
    "\u202e",        # right-to-left override (Cf, bidi)
    "\u2066",        # left-to-right isolate (Cf, bidi)
    "\u00ad",        # soft hyphen (Cf)
    "\x1b",          # escape, as in terminal colour codes (Cc)
    "\x07",          # bell (Cc)
    "\x85",          # next line (Cc)
    "\u2028",        # line separator (Zl)
    "\u2029",        # paragraph separator (Zp)
    "\ue000",        # private use (Co)
    "\u0378",        # unassigned (Cn)
]


@pytest.mark.parametrize("field", LABELS + TEXTS)
@pytest.mark.parametrize("hidden", HIDDEN_ANYWHERE)
def test_hidden_characters_are_rejected(client, field, hidden):
    assert_422(create(client, **{field: f"ADVISOR{hidden}01"}), field, "text_characters")


@pytest.mark.parametrize("field", LABELS)
@pytest.mark.parametrize("char", ["\n", "\r", "\t", "\u00a0", "\u3000", "\u2003", "\u200c", "\u200d"])
def test_labels_are_one_line_with_ordinary_spaces(client, field, char):
    # A no-break or ideographic space looks like a space but would not match
    # the assigned_to filter; labels are single-line.
    assert_422(create(client, **{field: f"ADVISOR{char}01"}), field, "text_characters")


@pytest.mark.parametrize("field", TEXTS)
@pytest.mark.parametrize("value", ["\u200d", "\u200c\u200d", "\u0301\u0301"])
def test_text_without_visible_characters_is_rejected(client, field, value):
    # Joiners are allowed inside long text, but never as the whole text.
    assert_422(create(client, **{field: value}), field, "text_not_visible")


@pytest.mark.parametrize("field", LABELS + TEXTS)
def test_zero_width_only_is_not_accepted_as_text(client, field):
    response = create(client, **{field: "\u200b\u200b"})
    assert response.status_code == 422 and field in response.text


def test_errors_do_not_echo_hidden_character_values(client):
    response = create(client, assigned_to="SECRET-ADVISOR\u200b", description="SECRET-TEXT\x1b")
    assert response.status_code == 422
    assert "SECRET" not in response.text and "\\u200b" not in response.text


def test_assigned_to_filter_uses_the_same_rules(client):
    for value in ["ADVISOR-01%E2%80%8B", "ADVISOR%C2%A001", "%E2%80%8B"]:
        assert_422(client.get(f"/interventions?assigned_to={value}"), "assigned_to", "text_characters")


@pytest.fixture
def reaches_database():
    """A session that raises on first use: a 500 then means validation passed and the route reached it."""

    class Stub:
        def __getattr__(self, name):
            raise RuntimeError("stub session reached")

    def stub_db():
        yield Stub()

    api.app.dependency_overrides[get_db] = stub_db
    try:
        with TestClient(api.app, raise_server_exceptions=False) as c:
            yield c
    finally:
        api.app.dependency_overrides.pop(get_db, None)


@pytest.mark.parametrize("field,value", [
    ("assigned_to", "Ana Mu\u00f1oz"),                                       # non-ASCII letters
    ("assigned_to", "\u0905\u0928\u0940\u0924\u093e \u0936\u0930\u094d\u092e\u093e"),   # Hindi name
    ("intervention_type", "academic support"),
    ("description", "Line one\nLine two\twith a tab"),
    ("description", "\u0915\u094d\u200d\u0937 conjunct with a zero-width joiner"),
    ("outcome_notes", "\U0001F469\u200d\U0001F4BB pairing session"),          # emoji ZWJ sequence
    ("outcome_notes", "Met twice.\r\nAgreed a plan."),
])
def test_ordinary_text_is_still_accepted(reaches_database, field, value):
    response = create(reaches_database, **{field: value})
    assert response.status_code == 500, response.text      # not 422: validation passed, the stub was reached


# ------------------------------------------------------------
# Repeated query parameters (review finding L2): every list endpoint
# ------------------------------------------------------------

LIST_PATHS = ["/students", "/assessments", f"/students/{ID}/assessments", "/interventions",
              f"/students/{ID}/interventions"]


@pytest.mark.parametrize("path", LIST_PATHS)
@pytest.mark.parametrize("query,names", [
    ("limit=5&limit=1", ["limit"]),
    ("offset=0&offset=0", ["offset"]),                      # even with the same value
    ("limit=1&offset=0&limit=2&offset=1", ["limit", "offset"]),
    ("zzz=1&zzz=2", ["zzz"]),
])
def test_repeated_query_parameters_are_422(client, path, query, names):
    payload = assert_422(client.get(f"{path}?{query}"), names[0], "duplicate_parameter")
    assert [d["field"] for d in payload["detail"]] == names
    assert payload["detail"][0]["message"] == "Query parameter given more than once; send it once."


@pytest.mark.parametrize("query", ["status=completed&status=planned", "priority=High&priority=Low",
                                   "assigned_to=SECRET-A&assigned_to=SECRET-B"])
def test_repeated_filters_are_not_silently_reduced_to_the_last(client, query):
    response = client.get(f"/interventions?{query}")
    assert response.status_code == 422 and "duplicate_parameter" in response.text
    assert "SECRET" not in response.text                     # values are not repeated


@pytest.mark.parametrize("path", LIST_PATHS)
def test_single_parameters_still_reach_the_database(reaches_database, path):
    response = reaches_database.get(f"{path}?limit=5&offset=0")
    assert response.status_code == 500, response.text       # passed validation, reached the stub


# ------------------------------------------------------------
# Lock timeout vs. outage (review finding L1 after L3)
# ------------------------------------------------------------

# Markers for driver/SQL text; kept out of the raising line, because logged
# tracebacks show source lines (code, not data).
_DRIVER_TEXT = "driver text with SECRET-ROW-DATA"
_SQL_TEXT = "SELECT ... SECRET-SQL"
_SQL_PARAMS = {"p": "SECRET-PARAM"}


class _DriverError(Exception):
    def __init__(self, sqlstate):
        super().__init__(_DRIVER_TEXT)
        self.sqlstate = sqlstate


def _failing_db(sqlstate):
    from sqlalchemy.exc import OperationalError

    class Failing:
        def __getattr__(self, name):
            raise OperationalError(_SQL_TEXT, _SQL_PARAMS, _DriverError(sqlstate))

    def stub_db():
        yield Failing()

    return stub_db


@pytest.mark.parametrize("sqlstate,status,error,level,retry_after", [
    ("55P03", 503, "database_busy", "WARNING", "5"),            # lock_not_available
    ("40P01", 503, "database_busy", "WARNING", "5"),            # deadlock_detected
    ("40001", 503, "database_busy", "WARNING", "5"),            # serialization_failure
    ("57014", 503, "database_cancelled", "WARNING", None),      # query_canceled: not called busy
    ("08006", 503, "database_unavailable", "ERROR", None),      # connection failure
    ("57P01", 503, "database_unavailable", "ERROR", None),      # server shutting down
    (None, 503, "database_unavailable", "ERROR", None),
])
def test_lock_timeout_is_busy_not_an_outage(monkeypatch, caplog, sqlstate, status, error, level, retry_after):
    import logging

    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)
    api.app.dependency_overrides[get_db] = _failing_db(sqlstate)
    try:
        with TestClient(api.app, raise_server_exceptions=False) as c, \
                caplog.at_level(logging.WARNING, logger="student_root"):
            response = c.patch(f"/interventions/{ID}", json={"status": "completed"})
    finally:
        api.app.dependency_overrides.pop(get_db, None)

    assert response.status_code == status and response.json()["error"] == error
    assert response.headers.get("Retry-After") == retry_after
    message = response.json()["message"]
    if error == "database_busy":
        assert message == api.BUSY_MESSAGE and "another request" not in message
    if error == "database_cancelled":
        assert message == api.CANCELLED_MESSAGE and "busy" not in message and "lock" not in message
    records = [r for r in caplog.records if r.name.startswith("student_root") and "PATCH" in r.getMessage()]
    assert [r.levelname for r in records] == [level]
    assert "PATCH /interventions/{intervention_id}" in caplog.text
    assert "SECRET" not in caplog.text and "SECRET" not in response.text
