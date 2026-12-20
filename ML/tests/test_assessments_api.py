"""
Assessment endpoint checks that need NO database server (M3 Stage 3):
request validation (422) before the model or the database is used, UUID
validation, model and database unavailability (503), and the API contract.
A stub session fails the test if a request reaches the database.

Behaviour against real PostgreSQL: test_assessments_postgres.py.
"""

import pytest
from fastapi.testclient import TestClient

from API import main as api
from API.db import database
from API.db.database import get_db
from API.model_state import ModelProvider
from API.schemas import EXAMPLE_REQUEST, AssessmentCreated, PredictionResponse
from model_service import load_artifacts


ID = "3f1c3c4e-8f0e-4c55-9b38-6a1e7f6c2d11"
ERROR_KEYS = {"error", "message", "detail"}


class UnusedSession:
    """Fails the test if a route touches the database."""

    def __getattr__(self, name):
        raise AssertionError(f"database used for an invalid request (session.{name})")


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


def request(**changes):
    data = {**EXAMPLE_REQUEST, **changes}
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
# POST /students/{student_id}/assess: validation happens before the model and the database
# ------------------------------------------------------------

@pytest.mark.parametrize("bad_id", ["123", "not-a-uuid", "3f1c3c4e-8f0e-4c55-9b38-6a1e7f6c2d1"])
def test_invalid_student_uuid_is_422(client, model_calls, bad_id):
    assert_422(client.post(f"/students/{bad_id}/assess", json=request()), "student_id", "uuid_parsing")
    assert model_calls == []


@pytest.mark.parametrize("changes,field,error_type", [
    ({"GPA": 4.5}, "GPA", "less_than_equal"),
    ({"GPA": -0.1}, "GPA", "greater_than_equal"),
    ({"Attendance_Rate": 101}, "Attendance_Rate", "less_than_equal"),
    ({"Age": "20"}, "Age", "float_type"),               # strict: no strings for numbers
    ({"Age": True}, "Age", "float_type"),
    ({"Stress_Index": 0}, "Stress_Index", "greater_than_equal"),
    ({"Assignment_Delay_Days": None}, "Assignment_Delay_Days", "float_type"),   # required, not nullable
])
def test_invalid_numerical_inputs_are_422(client, model_calls, changes, field, error_type):
    assert_422(client.post(f"/students/{ID}/assess", json=request(**changes)), field, error_type)
    assert model_calls == []


@pytest.mark.parametrize("changes,field", [
    ({"Semester": "Year 5"}, "Semester"),
    ({"Department": "Physics"}, "Department"),
    ({"Internet_Access": "yes"}, "Internet_Access"),
    ({"Parental_Education": "Doctorate"}, "Parental_Education"),
])
def test_invalid_categorical_inputs_are_422(client, model_calls, changes, field):
    assert_422(client.post(f"/students/{ID}/assess", json=request(**changes)), field, "literal_error")
    assert model_calls == []


@pytest.mark.parametrize("field", ["Age", "GPA", "Attendance_Rate", "Semester", "Department"])
def test_missing_required_input_is_422(client, model_calls, field):
    assert_422(client.post(f"/students/{ID}/assess", json=request(**{field: ...})), field, "missing")
    assert model_calls == []


@pytest.mark.parametrize("extra", [{"student_id": ID}, {"student_code": "OTHER-1"}, {"risk_level": "Low"},
                                   {"assessment_id": ID}, {"model_version": "9.9.9"}])
def test_body_cannot_name_a_student_or_set_results(client, model_calls, extra):
    # The student comes only from the URL; results come only from the model.
    field = next(iter(extra))
    assert_422(client.post(f"/students/{ID}/assess", json=request(**extra)), field, "extra_forbidden")
    assert model_calls == []


def test_errors_do_not_echo_values(client):
    response = client.post(f"/students/{ID}/assess", json=request(GPA=4.987654))
    assert "4.987654" not in response.text


# ------------------------------------------------------------
# History endpoints: parameter validation
# ------------------------------------------------------------

@pytest.mark.parametrize("path", ["/assessments/123", "/students/123/assessments"])
def test_invalid_uuid_in_history_paths_is_422(client, path):
    field = "assessment_id" if path.startswith("/assessments") else "student_id"
    assert_422(client.get(path), field, "uuid_parsing")


@pytest.mark.parametrize("query,field", [
    ("limit=0", "limit"), ("limit=201", "limit"), ("offset=-1", "offset"),
    (f"offset={2**63}", "offset"),
    ("risk_level=Critical", "risk_level"), ("risk_level=high", "risk_level"),
    ("model_version=", "model_version"), ("model_version=" + "9" * 21, "model_version"),
    ("model_version=2%000", "model_version"),
    ("sort=risk_probability", "sort"), ("student_id=" + ID, "student_id"),
])
@pytest.mark.parametrize("path", ["/assessments", f"/students/{ID}/assessments"])
def test_invalid_history_parameters_are_422(client, path, query, field):
    assert_422(client.get(f"{path}?{query}"), field)


# ------------------------------------------------------------
# Model and database availability
# ------------------------------------------------------------

def test_model_unavailable_is_503_before_the_database_is_used(client, monkeypatch):
    def fail():
        raise FileNotFoundError("C:\\models\\dropout_model.joblib")

    monkeypatch.setattr(api, "model_provider", ModelProvider(loader=fail))
    response = client.post(f"/students/{ID}/assess", json=request())
    assert response.status_code == 503 and response.json()["error"] == "model_unavailable"
    assert "joblib" not in response.text


@pytest.fixture
def real_db_dependency(monkeypatch):
    api.app.dependency_overrides.pop(get_db, None)
    monkeypatch.setattr(database, "ENV_FILE", database.ML_DIR / "nonexistent.env")
    database.dispose_engine()
    yield
    database.dispose_engine()


@pytest.mark.parametrize("method,path", [
    ("post", f"/students/{ID}/assess"), ("get", "/assessments"), ("get", f"/assessments/{ID}"),
    ("get", f"/students/{ID}/assessments"),
])
def test_database_not_configured_is_503(real_db_dependency, monkeypatch, model_calls, method, path):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with TestClient(api.app, raise_server_exceptions=False) as c:
        kwargs = {"json": request()} if method == "post" else {}
        response = getattr(c, method)(path, **kwargs)
    assert response.status_code == 503 and response.json()["error"] == "database_unavailable"
    assert model_calls == []          # nothing is scored that could not be saved


def test_predict_still_works_without_a_database(real_db_dependency, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with TestClient(api.app, raise_server_exceptions=False) as c:
        response = c.post("/predict", json=request())
    assert response.status_code == 200 and response.json()["risk_probability"] == 0.7602
    assert "assessment_id" not in response.json()


# ------------------------------------------------------------
# Contract
# ------------------------------------------------------------

def test_assessment_response_extends_the_prediction_response():
    added = set(AssessmentCreated.model_fields) - set(PredictionResponse.model_fields)
    assert added == {"assessment_id", "student_id", "assessment_date", "assessment_note"}


def test_no_binary_dropout_decision_in_any_response(client):
    fields = set(AssessmentCreated.model_fields)
    spec = api.app.openapi()["components"]["schemas"]
    for model in ("AssessmentCreated", "AssessmentRead", "AssessmentDetail"):
        fields |= set(spec[model]["properties"])
    assert not {f for f in fields if "dropout" in f.lower() or "decision" in f.lower() or "will_" in f.lower()}


def test_openapi_documents_assessment_endpoints(client):
    paths = api.app.openapi()["paths"]
    assert set(paths["/students/{student_id}/assess"]) == {"post"}
    assert {"201", "404", "422", "500", "503"} <= set(paths["/students/{student_id}/assess"]["post"]["responses"])
    for path in ("/assessments", "/assessments/{assessment_id}", "/students/{student_id}/assessments"):
        assert set(paths[path]) == {"get"}
    params = {p["name"] for p in paths["/assessments"]["get"]["parameters"]}
    assert params == {"limit", "offset", "risk_level", "model_version"}
