"""
API checks (M2): health, model info, prediction, input validation (422),
error handling (500/503), CORS and how the model service is loaded.

Run from the repository root:
    python -m pytest ML/tests
"""

import json
import logging

import pytest
from fastapi.testclient import TestClient

import model_service
import train
from API import config
from API import main as api
from API.model_state import ModelProvider
from API.schemas import EXAMPLE_REQUEST, StudentData
from model_service import InvalidStudentData, load_artifacts, load_metadata, validate_student
from student_risk import assess_student


METADATA = load_metadata()
RISK_BANDS = json.loads(model_service.RISK_BANDS_PATH.read_text(encoding="utf-8"))
REPORT = json.loads(model_service.EVALUATION_REPORT_PATH.read_text(encoding="utf-8"))

NUMERIC = {m["name"]: m for m in METADATA["numeric_features"]}
CATEGORICAL = {m["name"]: m for m in METADATA["categorical_features"]}
OPTIONAL = [n for n, m in {**NUMERIC, **CATEGORICAL}.items() if m["missing_allowed"]]
REQUIRED = [n for n, m in {**NUMERIC, **CATEGORICAL}.items() if not m["missing_allowed"]]

RESPONSE_KEYS = {
    # original fields
    "risk_probability", "risk_percentage", "risk_level", "risk_factors",
    "risk_reducing_factors", "recommendations",
    # M1 / M2
    "relative_risk_percentile", "risk_band_label", "suggested_action", "model_version",
    "input_warnings", "imputed_inputs", "ignored_inputs", "interpretation_note", "explanation_note",
}
FACTOR_KEYS = {"factor", "feature", "effect", "direction", "importance", "contribution", "detail"}
RECOMMENDATION_KEYS = {"type", "factor", "title", "description", "priority"}
ERROR_KEYS = {"error", "message", "detail"}


@pytest.fixture(autouse=True)
def app_logs_reach_caplog(monkeypatch):
    # In production the "student_root" logger does not propagate (its own
    # handler prevents duplicate entries). pytest's caplog listens on the root
    # logger, so tests let records propagate.
    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)


@pytest.fixture(scope="module")
def client():
    # The context manager runs the app's startup (lifespan), as uvicorn does.
    with TestClient(api.app) as c:
        yield c


@pytest.fixture
def unsafe_client():
    # Returns 500 responses instead of re-raising server errors into the test.
    with TestClient(api.app, raise_server_exceptions=False) as c:
        yield c


def request(**changes):
    body = {**EXAMPLE_REQUEST, **changes}
    return {k: v for k, v in body.items() if v is not ...}


def assert_422(response, field, error_type=None):
    assert response.status_code == 422, response.text
    body = response.json()
    assert set(body) == ERROR_KEYS
    assert body["error"] == "invalid_input"
    fields = {d["field"]: d for d in body["detail"]}
    assert field in fields, body
    if error_type:
        assert fields[field]["type"] == error_type
    assert fields[field]["message"]
    return body


# ------------------------------------------------------------
# GET /
# ------------------------------------------------------------

def test_health(client):
    response = client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["message"] == "Student Dropout Risk API is running"  # unchanged from v1
    assert body["model_loaded"] is True
    assert body["model_version"] == train.CURRENT.version == "2.0.0"


# ------------------------------------------------------------
# GET /model-info
# ------------------------------------------------------------

def test_model_info_describes_live_model(client):
    response = client.get("/model-info")

    assert response.status_code == 200
    info = response.json()
    assert info["model_version"] == "2.0.0"

    names = [f["name"] for f in info["inputs"]["numeric"]] + [f["name"] for f in info["inputs"]["categorical"]]
    assert sorted(names) == sorted(METADATA["model_inputs"])
    assert "Gender" not in names
    assert {f["name"] for f in info["ignored_fields"]} == {"Gender", "Semester_GPA", "CGPA"}

    gpa = next(f for f in info["inputs"]["numeric"] if f["name"] == "GPA")
    assert gpa["valid_range"] == [0, 4] and gpa["required"] is True
    dept = next(f for f in info["inputs"]["categorical"] if f["name"] == "Department")
    assert dept["categories"] == CATEGORICAL["Department"]["categories"]


def test_model_info_bands_and_metrics_match_artifacts(client):
    info = client.get("/model-info").json()

    bands = info["risk_bands"]["bands"]
    assert [(b["name"], b["min_score"]) for b in bands] == [(b["name"], b["min_score"]) for b in RISK_BANDS["bands"]]

    evaluation = info["evaluation"]
    assert evaluation["test"]["roc_auc"] == REPORT["test"]["v2_current"]["roc_auc"]
    assert evaluation["test"]["brier_score"] == REPORT["test"]["v2_current"]["brier_score"]
    assert evaluation["test_baselines"]["v1_original"]["roc_auc"] == REPORT["test"]["v1_original"]["roc_auc"]
    assert evaluation["risk_bands_on_test"] == REPORT["risk_bands"]["test"]
    assert "benchmark" in evaluation["dataset_note"].lower()


def test_model_info_exposes_no_paths_or_internals(client):
    text = client.get("/model-info").text

    for leak in ("ML/", "ML\\\\", ":\\\\", ".joblib", ".csv", "candidate", "sha256", "scikit_learn"):
        assert leak not in text, leak


# ------------------------------------------------------------
# POST /predict: valid input
# ------------------------------------------------------------

def test_valid_prediction(client):
    response = client.post("/predict", json=request())

    assert response.status_code == 200
    body = response.json()
    assert 0 < body["risk_probability"] < 1
    assert body["risk_percentage"] == pytest.approx(body["risk_probability"] * 100, abs=0.01)
    assert 0 <= body["relative_risk_percentile"] <= 100
    assert body["risk_level"] in {"High", "Medium", "Low"}
    assert body["model_version"] == "2.0.0"

    # Band is consistent with the published cut-offs.
    band = next(b for b in RISK_BANDS["bands"] if body["risk_probability"] >= b["min_score"])
    assert body["risk_level"] == band["name"]
    assert body["risk_band_label"] == band["label"]


def test_response_schema(client):
    body = client.post("/predict", json=request()).json()

    assert set(body) == RESPONSE_KEYS
    assert body["risk_factors"], "this example has risk-increasing factors"
    for factor in body["risk_factors"] + body["risk_reducing_factors"]:
        assert set(factor) == FACTOR_KEYS
    assert body["recommendations"]
    for rec in body["recommendations"]:
        assert set(rec) == RECOMMENDATION_KEYS
    for key in ("input_warnings", "imputed_inputs", "ignored_inputs"):
        assert isinstance(body[key], list)


def test_api_matches_service(client):
    # The route adds nothing and changes nothing: same result as the Python pipeline.
    assert client.post("/predict", json=request()).json() == json.loads(json.dumps(assess_student(request())))


def test_integer_values_are_accepted_for_numbers(client):
    response = client.post("/predict", json=request(GPA=2, Age=21, Attendance_Rate=90))
    assert response.status_code == 200


def test_out_of_training_range_is_a_warning_not_an_error(client):
    body = client.post("/predict", json=request(Travel_Time_Minutes=80)).json()
    assert any("Travel_Time_Minutes" in w for w in body["input_warnings"])


def test_original_v1_request_shape_still_works(client):
    # The original API required all 17 dataset columns, including Gender,
    # Semester_GPA and CGPA. Such requests still succeed.
    legacy = request(Gender="Male", Semester_GPA=1.8, CGPA=2.0)
    response = client.post("/predict", json=legacy)

    assert response.status_code == 200
    assert response.json()["ignored_inputs"] == ["CGPA", "Gender", "Semester_GPA"]


# ------------------------------------------------------------
# Missing fields
# ------------------------------------------------------------

@pytest.mark.parametrize("field", OPTIONAL)
def test_missing_optional_field_is_imputed(client, field):
    absent = client.post("/predict", json=request(**{field: ...}))
    null = client.post("/predict", json=request(**{field: None}))

    assert absent.status_code == null.status_code == 200
    assert absent.json()["imputed_inputs"] == [field]
    assert absent.json() == null.json()


def test_all_optional_fields_missing(client):
    response = client.post("/predict", json=request(**{f: ... for f in OPTIONAL}))

    assert response.status_code == 200
    assert sorted(response.json()["imputed_inputs"]) == sorted(OPTIONAL)
    # Imputed inputs are never presented as factors.
    factors = response.json()["risk_factors"] + response.json()["risk_reducing_factors"]
    assert not {f["feature"] for f in factors} & set(OPTIONAL)


@pytest.mark.parametrize("field", REQUIRED)
def test_missing_required_field_is_422(client, field):
    assert_422(client.post("/predict", json=request(**{field: ...})), field, "missing")


@pytest.mark.parametrize("field", REQUIRED)
def test_null_required_field_is_422(client, field):
    assert_422(client.post("/predict", json=request(**{field: None})), field)


def test_empty_body_lists_every_required_field(client):
    body = client.post("/predict", json={}).json()
    assert {d["field"] for d in body["detail"]} == set(REQUIRED)


# ------------------------------------------------------------
# Invalid numbers and categories
# ------------------------------------------------------------

@pytest.mark.parametrize("field,value,error_type", [
    ("GPA", 4.01, "less_than_equal"),
    ("GPA", -0.1, "greater_than_equal"),
    ("Attendance_Rate", 100.5, "less_than_equal"),
    ("Attendance_Rate", -1, "greater_than_equal"),
    ("Age", 13, "greater_than_equal"),
    ("Stress_Index", 0, "greater_than_equal"),
    ("Study_Hours_per_Day", 25, "less_than_equal"),
    ("GPA", "3.5", "float_type"),          # numbers as strings are not coerced
    ("Attendance_Rate", True, "float_type"),  # booleans are not numbers
    ("Age", [20], "float_type"),
])
def test_invalid_number_is_422(client, field, value, error_type):
    assert_422(client.post("/predict", json=request(**{field: value})), field, error_type)


@pytest.mark.parametrize("raw", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_non_finite_gpa_is_422(client, raw):
    body = json.dumps(request(GPA=0)).replace('"GPA": 0', f'"GPA": {raw}')
    response = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert_422(response, "GPA")


@pytest.mark.parametrize("field,value", [
    ("Department", "Computer Science"),
    ("Department", "cs"),               # exact spelling only
    ("Internet_Access", "yes"),
    ("Semester", "Year 5"),
    ("Parental_Education", "Doctorate"),
    ("Scholarship", 1),
])
def test_invalid_category_is_422(client, field, value):
    body = assert_422(client.post("/predict", json=request(**{field: value})), field)
    message = next(d["message"] for d in body["detail"] if d["field"] == field)
    if isinstance(value, str):
        # The message lists the accepted values.
        assert all(c in message for c in CATEGORICAL[field]["categories"])


@pytest.mark.parametrize("field,value", [("CGPA", 5), ("Semester_GPA", -1), ("CGPA", "high")])
def test_invalid_legacy_gpa_fields_are_422(client, field, value):
    # Ignored by the model, but an invalid GPA is still reported, not accepted.
    assert_422(client.post("/predict", json=request(**{field: value})), field)


def test_unknown_field_is_422(client):
    # A misspelt optional field must not be silently ignored (and the real one imputed).
    assert_422(client.post("/predict", json=request(Stress_index=5)), "Stress_index", "extra_forbidden")


def test_all_problems_reported_together(client):
    body = client.post("/predict", json=request(GPA=9, Department="Law", Age=...)).json()
    assert {d["field"] for d in body["detail"]} == {"GPA", "Department", "Age"}
    assert body["message"] == "The request has 3 invalid field(s)."


def test_malformed_json_is_422(client):
    response = client.post("/predict", content="{not json", headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "json_invalid"


def test_errors_do_not_echo_input_values(client):
    text = client.post("/predict", json=request(Gender="x" * 60, Age="Secret-Value")).text
    assert "Secret-Value" not in text
    assert "Traceback" not in text


# ------------------------------------------------------------
# Gender
# ------------------------------------------------------------

def test_gender_is_not_a_model_input():
    assert "Gender" not in load_artifacts().inputs
    assert "Gender" not in load_artifacts().model.feature_names_in_


@pytest.mark.parametrize("gender", ["Male", "Female", "Other", ""])
def test_gender_does_not_change_the_prediction(client, gender):
    without = client.post("/predict", json=request()).json()
    with_gender = client.post("/predict", json=request(Gender=gender)).json()

    # The only difference: Gender is reported as received-but-ignored.
    expected = {**without, "ignored_inputs": ["Gender"]}
    assert with_gender == expected


def test_gender_never_appears_in_factors_or_recommendations(client):
    text = json.dumps(client.post("/predict", json=request(Gender="Female")).json()["risk_factors"]).lower()
    assert "gender" not in text and "female" not in text


def test_gender_length_is_bounded(client):
    assert_422(client.post("/predict", json=request(Gender="x" * 51)), "Gender")


# ------------------------------------------------------------
# Server errors: 500 and 503, no internals leaked
# ------------------------------------------------------------

def test_unexpected_error_is_500_without_details(unsafe_client, monkeypatch, caplog):
    def boom(_):
        raise RuntimeError("internal detail C:\\secret\\path.joblib")

    monkeypatch.setattr(api, "assess_student", boom)
    response = unsafe_client.post("/predict", json=request(), headers={"Origin": "http://localhost:5173"})

    assert response.status_code == 500
    assert response.json() == {"error": "internal_error", "message": "An unexpected error occurred.", "detail": []}
    assert "secret" not in response.text and "Traceback" not in response.text
    # Still a CORS response, so the browser shows the error instead of a CORS failure.
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    # Logged on the server, once, with the traceback.
    records = [r for r in caplog.records if r.getMessage() == "Unhandled error on POST /predict"]
    assert len(records) == 1
    assert records[0].levelno == logging.ERROR and records[0].exc_info is not None
    assert "internal detail" in caplog.text


def test_service_validation_error_maps_to_422(client, monkeypatch):
    def reject(_):
        raise InvalidStudentData([{"field": "GPA", "message": "GPA is required", "type": "missing"}])

    monkeypatch.setattr(api, "assess_student", reject)
    assert_422(client.post("/predict", json=request()), "GPA", "missing")


def test_model_load_failure_returns_503(unsafe_client, monkeypatch):
    def fail():
        raise FileNotFoundError("C:\\models\\dropout_model.joblib")

    monkeypatch.setattr(api, "model_provider", ModelProvider(loader=fail))

    health = unsafe_client.get("/")
    assert health.status_code == 503
    assert health.json()["status"] == "unavailable" and health.json()["model_loaded"] is False

    for response in (unsafe_client.post("/predict", json=request()), unsafe_client.get("/model-info")):
        assert response.status_code == 503
        assert response.json()["error"] == "model_unavailable"
        assert "joblib" not in response.text



# ------------------------------------------------------------
# CORS
# ------------------------------------------------------------

@pytest.mark.parametrize("origin", ["http://localhost:5173", "http://127.0.0.1:5173"])
def test_cors_allows_local_vite(client, origin):
    preflight = client.options("/predict", headers={
        "Origin": origin, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == origin
    assert "POST" in preflight.headers["access-control-allow-methods"]

    response = client.post("/predict", json=request(), headers={"Origin": origin})
    assert response.headers["access-control-allow-origin"] == origin


def test_cors_rejects_other_origins(client):
    preflight = client.options("/predict", headers={
        "Origin": "https://evil.example", "Access-Control-Request-Method": "POST",
    })
    assert preflight.status_code == 400
    assert "access-control-allow-origin" not in preflight.headers

    response = client.get("/", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def test_cors_only_needed_methods(client):
    # GET/POST for prediction; PATCH/DELETE for the student endpoints (M3). Nothing else.
    for method in ("GET", "POST", "PATCH", "DELETE"):
        allowed = client.options("/students", headers={
            "Origin": "http://localhost:5173", "Access-Control-Request-Method": method,
        })
        assert allowed.status_code == 200, method
    for method in ("PUT", "TRACE"):
        refused = client.options("/predict", headers={
            "Origin": "http://localhost:5173", "Access-Control-Request-Method": method,
        })
        assert refused.status_code == 400, method


def test_cors_default_is_local_only_and_never_wildcard():
    assert config.cors_origins({}) == ["http://localhost:5173", "http://127.0.0.1:5173"]
    assert config.cors_origins({config.CORS_ENV_VAR: "  "}) == list(config.DEFAULT_CORS_ORIGINS)
    assert "*" not in config.DEFAULT_CORS_ORIGINS


def test_cors_origins_from_environment():
    env = {config.CORS_ENV_VAR: "https://advisor.example.edu, http://localhost:3000/"}
    assert config.cors_origins(env) == ["https://advisor.example.edu", "http://localhost:3000"]


def test_cors_wildcard_only_when_explicit(caplog):
    assert config.cors_origins({config.CORS_ENV_VAR: "*"}) == ["*"]
    assert "do not use this in production" in caplog.text


def test_cors_rejects_malformed_origin():
    with pytest.raises(ValueError, match="not an origin"):
        config.cors_origins({config.CORS_ENV_VAR: "localhost:5173"})


# ------------------------------------------------------------
# Model service: loaded once, scored once
# ------------------------------------------------------------

def test_model_loaded_once_not_per_request(client, monkeypatch):
    client.get("/")  # startup already loaded it

    def no_reload(*args, **kwargs):
        raise AssertionError("model loaded from disk during a request")

    monkeypatch.setattr(model_service.joblib, "load", no_reload)
    for _ in range(3):
        assert client.post("/predict", json=request()).status_code == 200
    assert client.get("/model-info").status_code == 200

    assert model_service.load_artifacts() is model_service.load_artifacts()


def test_one_model_call_per_prediction(client, monkeypatch):
    model = load_artifacts().model
    original = model.predict_proba
    calls = []

    def counting(X):
        calls.append(len(X))
        return original(X)

    monkeypatch.setattr(model, "predict_proba", counting)

    assert client.post("/predict", json=request()).status_code == 200
    assert calls == [1]

    calls.clear()
    assess_student(request())
    assert calls == [1]


def test_request_schema_is_generated_from_metadata():
    fields = StudentData.model_fields
    assert set(METADATA["model_inputs"]) <= set(fields)
    assert set(fields) - set(METADATA["model_inputs"]) == {"Gender", "Semester_GPA", "CGPA"}

    for name in REQUIRED:
        assert fields[name].is_required(), name
    for name in OPTIONAL + ["Gender", "Semester_GPA", "CGPA"]:
        assert not fields[name].is_required(), name


def test_openapi_documents_the_contract(client):
    spec = client.get("/openapi.json").json()
    assert {"/", "/model-info", "/predict"} <= set(spec["paths"])
    assert "422" in spec["paths"]["/predict"]["post"]["responses"]
    assert spec["components"]["schemas"]["StudentData"]["additionalProperties"] is False


def test_service_errors_are_structured():
    with pytest.raises(InvalidStudentData) as exc:
        validate_student({**request(), "GPA": 7, "Department": "Law", "Age": None})

    by_field = {e["field"]: e for e in exc.value.field_errors}
    assert by_field["GPA"]["type"] == "out_of_range"
    assert by_field["Department"]["type"] == "unknown_category"
    assert by_field["Age"]["type"] == "missing"
    assert exc.value.errors == [e["message"] for e in exc.value.field_errors]
