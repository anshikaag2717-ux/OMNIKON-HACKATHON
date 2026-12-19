"""
Student endpoint checks that need NO database server (M3 Stage 2): request
validation (422), UUID validation, unknown fields, database-unavailable
handling (503) and the API contract. A stub session makes sure invalid
requests never reach the database.

Behaviour against real PostgreSQL: test_students_postgres.py.
"""

import types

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


# student_code: ASCII allowlist (security review M2/F1)
# Every Unicode case found in the reviews, plus ASCII characters outside the
# allowlist. Each must be rejected on create and on update.

REJECTED_CODE_CHARACTERS = {
    "Cyrillic A (U+0410)": "\u0410",
    "Greek O (U+039F)": "\u039f",
    "fullwidth A (U+FF21)": "\uff21",
    "Latin e with acute, composed (NFC)": "\u00e9",
    "e + combining acute (NFD)": "e\u0301",
    "lone combining acute (U+0301)": "\u0301",
    "combining grapheme joiner (U+034F)": "\u034f",
    "variation selector (U+FE0F)": "\ufe0f",
    "zero-width space (U+200B)": "\u200b",
    "zero-width joiner (U+200D)": "\u200d",
    "byte-order mark (U+FEFF)": "\ufeff",
    "soft hyphen (U+00AD)": "\u00ad",
    "right-to-left override (U+202E)": "\u202e",
    "left-to-right isolate (U+2066)": "\u2066",
    "no-break space (U+00A0)": "\u00a0",
    "ideographic space (U+3000)": "\u3000",
    "line separator (U+2028)": "\u2028",
    "paragraph separator (U+2029)": "\u2029",
    "Hangul filler (U+3164)": "\u3164",
    "Braille blank (U+2800)": "\u2800",
    "Devanagari digit one (U+0967)": "\u0967",
    "Arabic-Indic digit one (U+0661)": "\u0661",
    "sharp s (U+00DF)": "\u00df",
    "emoji (U+1F393)": "\U0001f393",
    "NUL": "\x00",
    "escape (ESC)": "\x1b",
    "space": " ",
    "tab": "\t",
    "newline": "\n",
    "carriage return": "\r",
    "apostrophe": "'",
    "semicolon": ";",
    "percent": "%",
    "plus": "+",
    "comma": ",",
    "backslash": "\\",
    "at sign": "@",
    "hash": "#",
}
ASCII_WHITESPACE_AT_ENDS_IS_TRIMMED = {" ", "\t", "\n", "\r"}


def _code_cases():
    for label, char in REJECTED_CODE_CHARACTERS.items():
        yield pytest.param("SECRET-A" + char + "B", id=f"inside: {label}")
        if char not in ASCII_WHITESPACE_AT_ENDS_IS_TRIMMED:
            yield pytest.param(char + "SECRET-AB", id=f"leading: {label}")
            yield pytest.param("SECRET-AB" + char, id=f"trailing: {label}")


@pytest.mark.parametrize("code", _code_cases())
def test_student_code_accepts_only_the_ascii_allowlist(client, code):
    for response in (client.post("/students", json=body(student_code=code)),
                     client.patch(f"/students/{ID}", json={"student_code": code})):
        payload = assert_422(response, "student_code", "string_pattern_mismatch")
        assert "SECRET" not in response.text                    # the value is not echoed
        assert "ASCII letters" in payload["detail"][0]["message"]


def test_student_code_allowed_characters_and_upper_case():
    from API.schemas import StudentCreate, StudentUpdate
    assert StudentCreate(**body(student_code="cs-2026/001.a_b")).student_code == "CS-2026/001.A_B"
    assert StudentCreate(**body(student_code="AZaz09-_/.")).student_code == "AZAZ09-_/."
    assert StudentUpdate(student_code="cs-2026-001").changes() == {"student_code": "CS-2026-001"}


def test_student_code_trims_only_ascii_whitespace():
    from API.schemas import StudentCreate
    assert StudentCreate(**body(student_code=" \t\n\r\f\vcs-1 \t\r\n")).student_code == "CS-1"


def test_student_code_length_is_checked_after_trimming():
    from API.schemas import StudentCreate
    assert StudentCreate(**body(student_code="  " + "a" * 50 + "  ")).student_code == "A" * 50
    with pytest.raises(Exception) as info:
        StudentCreate(**body(student_code="a" * 51))
    assert info.value.errors()[0]["type"] == "string_too_long"


def test_student_code_is_documented_with_its_pattern():
    props = api.app.openapi()["components"]["schemas"]["StudentCreate"]["properties"]["student_code"]
    assert props["pattern"] == "^[A-Za-z0-9_./-]+$"
    assert "A-Z a-z 0-9 - _ / ." in props["description"]


# Names and departments: Unicode allowed, normalised to NFC (security review M2)

def test_text_is_normalised_to_one_unicode_form():
    import unicodedata
    from API.schemas import StudentCreate, StudentListParams

    composed, decomposed = unicodedata.normalize("NFC", "José"), unicodedata.normalize("NFD", "José")
    assert composed != decomposed
    created = StudentCreate(**body(name=decomposed, department=decomposed))
    assert created.name == created.department == composed
    assert StudentListParams(department=decomposed).department == composed


def test_length_limit_applies_to_the_normalised_form(client):
    from API.schemas import StudentCreate
    # 200 decomposed "é" = 400 code points before NFC, 200 after: fits String(200).
    assert len(StudentCreate(**body(name="e\u0301" * 200)).name) == 200
    # U+0958 becomes 2 code points under NFC: 101 of them (202 stored) are too long.
    assert_422(client.post("/students", json=body(name="\u0958" * 101)), "name", "string_too_long")


def test_openapi_documents_the_text_length_limits():
    schemas = api.app.openapi()["components"]["schemas"]
    for model in ("StudentCreate", "StudentUpdate"):
        props = schemas[model]["properties"]
        limits = {f: props[f].get("maxLength") for f in ("student_code", "name", "department")}
        assert limits == {"student_code": 50, "name": 200, "department": 100}, (model, props)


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


@pytest.mark.parametrize("field", ["name", "department"])     # student_code: covered by the ASCII allowlist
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


class _FakeCheckViolation(Exception):
    """Stands in for psycopg.errors.CheckViolation: message quotes the row, like PostgreSQL's DETAIL."""

    sqlstate = "23514"

    def __init__(self):
        super().__init__('new row for relation "students" violates check constraint '
                         '"ck_students_semester_not_blank"\nDETAIL:  Failing row contains '
                         '(3f1c3c4e, FAKE-CODE-991, Fake Student Name, CS,    , 2025).')
        self.diag = types.SimpleNamespace(table_name="students", column_name=None,
                                          constraint_name="ck_students_semester_not_blank")


@pytest.mark.parametrize("wrap", ["sqlalchemy", "chained"])
def test_database_error_logs_a_summary_without_student_data(client, monkeypatch, caplog, wrap):
    # Security review F2: the log must not contain the driver text / DETAIL.
    import logging
    from sqlalchemy.exc import IntegrityError
    from API import students as student_routes

    def fail(*args, **kwargs):
        error = IntegrityError("INSERT INTO students ...", {"name": "Fake Student Name"}, _FakeCheckViolation())
        if wrap == "sqlalchemy":
            raise error
        message = "wrapper mentioning " + error.params["name"]    # runtime data, as real code might add
        raise RuntimeError(message) from error

    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)
    monkeypatch.setattr(student_routes.repository, "list_students", fail)
    with caplog.at_level(logging.ERROR, logger="student_root"):
        response = client.get("/students")

    assert response.status_code == 500
    for secret in ("Fake Student Name", "FAKE-CODE-991", "Failing row", "DETAIL"):
        assert secret not in caplog.text, secret
        assert secret not in response.text
    assert "_FakeCheckViolation" in caplog.text and "sqlstate=23514" in caplog.text
    assert "table=students" in caplog.text and "constraint=ck_students_semester_not_blank" in caplog.text
    assert "test_students_api.py" in caplog.text            # code locations are kept


@pytest.mark.parametrize("error_class,status", [
    ("OperationalError", 503),      # database_unreachable handler
    ("InterfaceError", 503),
    ("ProgrammingError", 500),      # database_programming_error, non-schema branch
    ("DataError", 422),             # database_rejected_value handler
])
def test_every_database_error_handler_omits_driver_text(client, monkeypatch, caplog, error_class, status):
    import logging
    import sqlalchemy.exc
    from API import students as student_routes

    def fail(*args, **kwargs):
        raise getattr(sqlalchemy.exc, error_class)("SELECT ...", {}, _FakeCheckViolation())

    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)
    monkeypatch.setattr(student_routes.repository, "list_students", fail)
    with caplog.at_level(logging.WARNING, logger="student_root"):
        response = client.get("/students")

    assert response.status_code == status
    assert "sqlstate=23514" in caplog.text                   # a summary was logged...
    for secret in ("Fake Student Name", "FAKE-CODE-991", "Failing row", "DETAIL"):
        assert secret not in caplog.text, secret              # ...without the driver text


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


@pytest.mark.parametrize("path", ["/dashboard/summary", "/students?q=x&risk_level=High&sort=risk"])
def test_triage_endpoints_without_a_database_are_503(real_db_dependency, monkeypatch, path):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with TestClient(api.app, raise_server_exceptions=False) as c:
        response = c.get(path)
    assert response.status_code == 503 and response.json()["error"] == "database_unavailable"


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
