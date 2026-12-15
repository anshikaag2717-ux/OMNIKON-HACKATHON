"""
Student endpoint checks that need NO database server (M3 Stage 2): request
validation (422), UUID validation, unknown fields, database-unavailable
handling (503) and the API contract. A stub session makes sure invalid
requests never reach the database.

Behaviour against real PostgreSQL: test_students_postgres.py.
"""

import pytest
from fastapi.testclient import TestClient

from API import main as api
from API.db import database
from API.db.database import get_db
from API.schemas import PG_BIGINT_MAX, SEMESTERS, STUDENT_EXAMPLE


VALID = dict(STUDENT_EXAMPLE)
ID = "3f1c3c4e-8f0e-4c55-9b38-6a1e7f6c2d11"
ERROR_KEYS = {"error", "message", "detail"}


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


def body(**changes):
    data = {**VALID, **changes}
    return {k: v for k, v in data.items() if v is not ...}


def assert_422(response, field, error_type=None):
    assert response.status_code == 422, response.text
    payload = response.json()
    assert set(payload) == ERROR_KEYS and payload["error"] == "invalid_input"
    details = {d["field"]: d for d in payload["detail"]}
    assert field in details, payload
    if error_type:
        assert details[field]["type"] == error_type, details[field]
    return payload


# ------------------------------------------------------------
# POST /students validation
# ------------------------------------------------------------

@pytest.mark.parametrize("field", ["student_code", "name", "department", "semester", "enrollment_year"])
def test_create_requires_every_field(client, field):
    assert_422(client.post("/students", json=body(**{field: ...})), field, "missing")


@pytest.mark.parametrize("field", ["student_code", "name", "department"])
@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_text_fields_must_not_be_blank_after_trimming(client, field, value):
    assert_422(client.post("/students", json=body(**{field: value})), field, "string_too_short")


@pytest.mark.parametrize("field,limit", [("student_code", 50), ("name", 200), ("department", 100)])
def test_text_length_limits_match_the_database(client, field, limit):
    assert_422(client.post("/students", json=body(**{field: "x" * (limit + 1)})), field, "string_too_long")


@pytest.mark.parametrize("field,value", [
    ("student_code", 12345), ("name", ["A"]), ("department", True), ("semester", 2),
])
def test_text_fields_must_be_strings(client, field, value):
    assert_422(client.post("/students", json=body(**{field: value})), field)


@pytest.mark.parametrize("value", ["Year 5", "year 2", "2", "Semester 3", ""])
def test_semester_must_be_a_model_category(client, value):
    payload = assert_422(client.post("/students", json=body(semester=value)), "semester", "literal_error")
    message = next(d["message"] for d in payload["detail"] if d["field"] == "semester")
    assert all(s in message for s in SEMESTERS)


def test_semesters_come_from_the_model_metadata():
    assert SEMESTERS == ("Year 1", "Year 2", "Year 3", "Year 4")


@pytest.mark.parametrize("value,error_type", [
    (1899, "greater_than_equal"), (2101, "less_than_equal"),
    ("2024", "int_type"), (2024.5, "int_type"), (True, "int_type"),
])
def test_enrollment_year_matches_the_database_constraint(client, value, error_type):
    assert_422(client.post("/students", json=body(enrollment_year=value)), "enrollment_year", error_type)


@pytest.mark.parametrize("extra", [{"gender": "F"}, {"Gender": "Male"}, {"id": ID}, {"created_at": "2026-01-01"},
                                   {"Student_Code": "X"}])
def test_unknown_fields_rejected(client, extra):
    response = client.post("/students", json={**VALID, **extra})
    (field,) = extra
    payload = assert_422(response, field, "extra_forbidden")
    assert "/docs" in payload["detail"][0]["message"]


def test_errors_do_not_echo_values(client):
    response = client.post("/students", json=body(name="", student_code="Secret-Code-" + "x" * 60))
    assert "Secret-Code" not in response.text


# Unicode (security review M2): one stored form per text, no invisible code characters

INVISIBLE = ["\u200b", "\ufeff", "\u00ad", "\u202e", "\u2066", "\x1b"]   # zero-width space, BOM, soft
                                                                          # hyphen, RTL override, isolate, ESC
WHITESPACE_CONTROLS = ["\n", "\t", "\r"]                                    # trimmed at the ends, rejected inside


@pytest.mark.parametrize("code", [
    *("SECRET-A" + c + "B" for c in INVISIBLE + WHITESPACE_CONTROLS),
    *("SECRET-AB" + c for c in INVISIBLE),
    *(c + "SECRET-AB" for c in INVISIBLE),
])
def test_student_code_rejects_control_and_invisible_characters(client, code):
    for response in (client.post("/students", json=body(student_code=code)),
                     client.patch(f"/students/{ID}", json={"student_code": code})):
        payload = assert_422(response, "student_code", "value_error")
        assert "SECRET" not in response.text
        assert "invisible" in payload["detail"][0]["message"]


def test_text_is_normalised_to_one_unicode_form():
    import unicodedata
    from API.schemas import StudentCreate, StudentListParams, StudentUpdate

    composed, decomposed = unicodedata.normalize("NFC", "José"), unicodedata.normalize("NFD", "José")
    assert composed != decomposed
    created = StudentCreate(**body(student_code=decomposed, name=decomposed, department=decomposed))
    assert created.student_code == created.name == created.department == composed
    assert StudentUpdate(student_code=decomposed).changes() == {"student_code": composed}
    assert StudentListParams(department=decomposed).department == composed


def test_length_limit_applies_to_the_normalised_form(client):
    from API.schemas import StudentCreate
    # 50 decomposed "é" = 100 code points before NFC, 50 after: fits String(50).
    assert len(StudentCreate(**body(student_code="e\u0301" * 50)).student_code) == 50
    # U+0958 becomes 2 code points under NFC: 26 of them (52 stored) are too long.
    assert_422(client.post("/students", json=body(student_code="\u0958" * 26)), "student_code", "string_too_long")


def test_openapi_documents_the_text_length_limits():
    schemas = api.app.openapi()["components"]["schemas"]
    for model in ("StudentCreate", "StudentUpdate"):
        props = schemas[model]["properties"]
        limits = {f: props[f].get("maxLength") for f in ("student_code", "name", "department")}
        assert limits == {"student_code": 50, "name": 200, "department": 100}, (model, props)


def test_trailing_newline_is_trimmed_not_rejected():
    from API.schemas import StudentCreate
    assert StudentCreate(**body(student_code=" \tS-1\r\n")).student_code == "S-1"


def test_names_keep_joiners_needed_by_indic_scripts():
    # ZWJ/ZWNJ are invisible (Cf) but part of correct Devanagari spelling,
    # so only student_code rejects them.
    from API.schemas import StudentCreate
    name = "क्\u200dष नाम\u200c"
    assert StudentCreate(**body(name=name)).name == name


# ------------------------------------------------------------
# PATCH /students/{id} validation
# ------------------------------------------------------------

def test_patch_needs_at_least_one_field(client):
    response = client.patch(f"/students/{ID}", json={})
    assert response.status_code == 422
    assert "at least one field" in response.json()["detail"][0]["message"].lower()


@pytest.mark.parametrize("field", ["student_code", "name", "department", "semester", "enrollment_year"])
def test_patch_rejects_null(client, field):
    assert_422(client.patch(f"/students/{ID}", json={field: None}), field)


@pytest.mark.parametrize("changes,field", [
    ({"name": "  "}, "name"), ({"semester": "Year 9"}, "semester"),
    ({"enrollment_year": 3000}, "enrollment_year"), ({"gender": "M"}, "gender"),
])
def test_patch_validates_like_create(client, changes, field):
    assert_422(client.patch(f"/students/{ID}", json=changes), field)


# ------------------------------------------------------------
# UUIDs and query parameters
# ------------------------------------------------------------

@pytest.mark.parametrize("bad_id", ["123", "not-a-uuid", "3f1c3c4e-8f0e-4c55-9b38-6a1e7f6c2d1", "%20"])
@pytest.mark.parametrize("method", ["get", "patch", "delete"])
def test_invalid_uuid_is_422(client, method, bad_id):
    kwargs = {"json": {"name": "X"}} if method == "patch" else {}
    response = getattr(client, method)(f"/students/{bad_id}", **kwargs)
    assert_422(response, "student_id", "uuid_parsing")


@pytest.mark.parametrize("query,field", [
    ("limit=0", "limit"), ("limit=201", "limit"), ("limit=abc", "limit"), ("offset=-1", "offset"),
    ("semester=Year%205", "semester"), ("department=", "department"), ("sort=name", "sort"),
])
def test_invalid_list_parameters_are_422(client, query, field):
    assert_422(client.get(f"/students?{query}"), field)


def test_offset_is_limited_to_what_postgresql_accepts(client):
    # A larger OFFSET made PostgreSQL fail with "bigint out of range" (500).
    assert_422(client.get(f"/students?offset={PG_BIGINT_MAX + 1}"), "offset", "less_than_equal")
    assert_422(client.get("/students?offset=100000000000000000000"), "offset", "less_than_equal")


@pytest.mark.parametrize("field", ["student_code", "name", "department"])
def test_nul_character_is_rejected_on_create_and_update(client, field):
    # PostgreSQL text cannot contain NUL; it used to reach the database and give a 500.
    payload = assert_422(client.post("/students", json=body(**{field: "A\u0000B"})), field, "value_error")
    assert "NUL" in {d["field"]: d for d in payload["detail"]}[field]["message"]
    assert_422(client.patch(f"/students/{ID}", json={field: "A\u0000B"}), field, "value_error")


def test_nul_character_is_rejected_in_the_department_filter(client):
    assert_422(client.get("/students?department=C%00S"), "department", "value_error")


def test_database_data_error_is_422_without_details(client, monkeypatch, caplog):
    # Safety net: a value that passes validation but PostgreSQL rejects.
    from sqlalchemy.exc import DataError
    from API import students as student_routes

    class DriverError(Exception):
        pass

    def reject(*args, **kwargs):
        raise DataError("SELECT secret_statement", {"p": "secret-value"}, DriverError("secret detail"))

    monkeypatch.setattr(student_routes.repository, "list_students", reject)
    response = client.get("/students")
    assert response.status_code == 422
    assert response.json() == {"error": "invalid_input",
                               "message": "A value in the request cannot be stored by the database.", "detail": []}
    assert "secret" not in response.text


class _DriverError(Exception):
    def __init__(self, sqlstate):
        super().__init__("secret driver detail")
        self.sqlstate = sqlstate


def _raise_programming_error(sqlstate):
    from sqlalchemy.exc import ProgrammingError

    def fail(*args, **kwargs):
        raise ProgrammingError("SELECT secret_statement", {}, _DriverError(sqlstate))
    return fail


@pytest.mark.parametrize("sqlstate", ["42P01", "42703"])          # undefined table / column
def test_missing_schema_is_503_with_a_hint_in_the_log(client, monkeypatch, caplog, sqlstate):
    import logging
    from API import students as student_routes

    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)
    monkeypatch.setattr(student_routes.repository, "list_students", _raise_programming_error(sqlstate))
    with caplog.at_level(logging.ERROR, logger="student_root"):
        response = client.get("/students")

    assert response.status_code == 503
    assert response.json() == {"error": "database_unavailable",
                               "message": "The database is not available. Try again later.", "detail": []}
    assert "secret" not in response.text
    assert "alembic upgrade head" in caplog.text


def test_other_programming_errors_stay_500(client, monkeypatch):
    # e.g. a syntax error is a bug in our SQL, not a setup problem.
    from API import students as student_routes

    monkeypatch.setattr(student_routes.repository, "list_students", _raise_programming_error("42601"))
    response = client.get("/students")
    assert response.status_code == 500
    assert response.json() == {"error": "internal_error", "message": "An unexpected error occurred.", "detail": []}
    assert "secret" not in response.text


# ------------------------------------------------------------
# Database not available
# ------------------------------------------------------------

@pytest.fixture
def real_db_dependency(monkeypatch):
    api.app.dependency_overrides.pop(get_db, None)
    monkeypatch.setattr(database, "ENV_FILE", database.ML_DIR / "nonexistent.env")
    database.dispose_engine()
    yield
    database.dispose_engine()


def test_database_not_configured_is_503(real_db_dependency, monkeypatch, caplog):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with TestClient(api.app, raise_server_exceptions=False) as c:
        response = c.get("/students")

    assert response.status_code == 503
    assert response.json() == {"error": "database_unavailable",
                               "message": "The database is not available. Try again later.", "detail": []}


def test_database_unreachable_is_503_without_details(real_db_dependency, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://user:hunter2@127.0.0.1:5999/student_root_dev")
    with TestClient(api.app, raise_server_exceptions=False) as c:
        response = c.post("/students", json=VALID)

    assert response.status_code == 503 and response.json()["error"] == "database_unavailable"
    for leak in ("hunter2", "5999", "127.0.0.1", "psycopg", "Traceback"):
        assert leak not in response.text


def test_prediction_works_without_a_database(real_db_dependency, monkeypatch):
    from API.schemas import EXAMPLE_REQUEST
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with TestClient(api.app) as c:
        assert c.post("/predict", json=EXAMPLE_REQUEST).status_code == 200


# ------------------------------------------------------------
# Contract
# ------------------------------------------------------------

def test_openapi_documents_student_endpoints(client):
    spec = client.get("/openapi.json").json()
    paths = spec["paths"]
    assert set(paths["/students"]) == {"get", "post"}
    assert set(paths["/students/{student_id}"]) == {"get", "patch", "delete"}
    assert "409" in paths["/students"]["post"]["responses"]
    assert "404" in paths["/students/{student_id}"]["get"]["responses"]
    assert spec["components"]["schemas"]["StudentCreate"]["additionalProperties"] is False


def test_predict_unknown_field_message_unchanged(client):
    from API.schemas import EXAMPLE_REQUEST
    response = client.post("/predict", json={**EXAMPLE_REQUEST, "Typo": 1})
    assert response.json()["detail"][0]["message"] == \
        "Unknown field: not an input of this API (see GET /model-info for accepted fields)."
