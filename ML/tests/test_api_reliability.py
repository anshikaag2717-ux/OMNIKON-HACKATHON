"""
Regression tests for the M2 review fixes:

  1. missing / broken feature_metadata.json is reported clearly at startup
  2. structured, non-duplicated application logging
  3. validation errors never contain the submitted values
  4. model-loading failures: logged once, retried at most every 30 s, recoverable
  6. /model-info response contract, with evaluation: null for a bad report

Run from the repository root:
    python -m pytest ML/tests
"""

import copy
import io
import json
import logging
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import model_service
from API import config
from API import main as api
from API.model_state import RETRY_SECONDS, ModelProvider
from API.schemas import EXAMPLE_REQUEST, ModelInfoResponse
from model_service import Artifacts, InvalidStudentData, MetadataError, load_artifacts, validate_student
from student_risk import assess_student


ML_DIR = Path(__file__).resolve().parent.parent
REAL_REPORT = json.loads(model_service.EVALUATION_REPORT_PATH.read_text(encoding="utf-8"))
REAL_METADATA = json.loads(model_service.METADATA_PATH.read_text(encoding="utf-8"))
REAL_BANDS = json.loads(model_service.RISK_BANDS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def app_logs_reach_caplog(monkeypatch):
    monkeypatch.setattr(logging.getLogger("student_root"), "propagate", True)


@pytest.fixture
def client():
    with TestClient(api.app, raise_server_exceptions=False) as c:
        yield c


def request(**changes):
    return {**EXAMPLE_REQUEST, **changes}


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def errors_logged(caplog, logger="student_root.api.model"):
    return [r for r in caplog.records if r.name == logger and r.levelno >= logging.ERROR]


# ============================================================
# 1. Metadata required at startup
# ============================================================

@pytest.fixture
def metadata_file(tmp_path, monkeypatch):
    """Point the service at a temporary feature_metadata.json (or none); restore the cache after."""

    path = tmp_path / "feature_metadata.json"
    monkeypatch.setattr(model_service, "METADATA_PATH", path)
    model_service.load_metadata.cache_clear()
    yield path
    model_service.load_metadata.cache_clear()


def test_missing_metadata_is_named_clearly(metadata_file):
    with pytest.raises(MetadataError, match=r"feature_metadata\.json is missing.*request schema"):
        model_service.load_metadata()


def test_invalid_json_metadata(metadata_file):
    metadata_file.write_text("{not json", encoding="utf-8")
    with pytest.raises(MetadataError, match="is not valid JSON"):
        model_service.load_metadata()


def test_incomplete_metadata_lists_what_is_missing(metadata_file):
    broken = copy.deepcopy(REAL_METADATA)
    del broken["model_inputs"]
    next(f for f in broken["numeric_features"] if f["name"] == "GPA").pop("valid_range")
    metadata_file.write_text(json.dumps(broken), encoding="utf-8")

    with pytest.raises(MetadataError) as exc:
        model_service.load_metadata()
    assert "model_inputs" in str(exc.value)
    assert "numeric_features[GPA].valid_range" in str(exc.value)


def test_api_refuses_to_start_without_metadata(tmp_path):
    # A fresh interpreter, as at server start: the import fails with a clear,
    # structured CRITICAL log line naming the file.
    script = (
        "import sys; sys.path[:0] = [sys.argv[1], sys.argv[2]];"
        "import model_service; from pathlib import Path;"
        "model_service.METADATA_PATH = Path(sys.argv[3]);"
        "import API.main"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(ML_DIR), str(ML_DIR / "src"), str(tmp_path / "missing.json")],
        capture_output=True, text=True, timeout=120,
        env={**__import__("os").environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert result.returncode != 0
    assert re.search(r"CRITICAL +student_root\.api: Cannot start the API: Model metadata file "
                     r"models/feature_metadata\.json is missing", result.stderr), result.stderr
    assert "MetadataError" in result.stderr


def test_incomplete_risk_bands_are_not_hidden():
    artifacts = load_artifacts()
    broken = copy.deepcopy(REAL_BANDS)
    del broken["bands"][0]["min_score"]
    del broken["percentile_definition"]

    with pytest.raises(RuntimeError, match=r"risk_bands\.json is incomplete.*percentile_definition.*bands\[0\]\.min_score"):
        Artifacts(artifacts.model, artifacts.metadata, broken)


def test_incomplete_risk_bands_make_the_api_unavailable(client, monkeypatch):
    artifacts = load_artifacts()
    broken = copy.deepcopy(REAL_BANDS)
    del broken["bands"][1]["label"]

    monkeypatch.setattr(api, "model_provider",
                        ModelProvider(loader=lambda: Artifacts(artifacts.model, artifacts.metadata, broken)))
    assert client.get("/model-info").status_code == 503
    assert client.post("/predict", json=request()).status_code == 503


# ============================================================
# 2. Logging
# ============================================================

def marked_handlers():
    return [h for h in logging.getLogger("student_root").handlers if getattr(h, "_student_root", False)]


def test_logging_configured_once_without_propagation():
    config.configure_logging()
    config.configure_logging()

    assert len(marked_handlers()) == 1
    # Production setting (the autouse fixture re-enables propagation for caplog only).
    logging.getLogger("student_root").propagate = False
    try:
        assert config.configure_logging().propagate is False
    finally:
        logging.getLogger("student_root").propagate = True


def test_log_format_has_timestamp_level_name_and_traceback():
    handler = marked_handlers()[0]
    stream = io.StringIO()
    old = handler.setStream(stream)
    try:
        log = logging.getLogger("student_root.api.test")
        try:
            raise ValueError("boom")
        except ValueError:
            log.exception("Something failed")
        log.info("Started")
    finally:
        handler.setStream(old)

    lines = stream.getvalue().splitlines()
    assert re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{4} ERROR +student_root\.api\.test: Something failed$",
                    lines[0])
    assert "Traceback (most recent call last)" in stream.getvalue() and "ValueError: boom" in stream.getvalue()
    assert re.search(r"INFO +student_root\.api\.test: Started$", lines[-1])


def test_no_duplicate_entries_when_root_also_has_a_handler():
    app_logger = logging.getLogger("student_root")
    handler = marked_handlers()[0]
    ours, theirs = io.StringIO(), io.StringIO()
    root_handler = logging.StreamHandler(theirs)
    logging.getLogger().addHandler(root_handler)
    old = handler.setStream(ours)
    app_logger.propagate = False   # the production setting
    try:
        logging.getLogger("student_root.api").warning("only once")
    finally:
        app_logger.propagate = True
        handler.setStream(old)
        logging.getLogger().removeHandler(root_handler)

    assert ours.getvalue().count("only once") == 1
    assert theirs.getvalue() == ""


def test_log_level_from_environment():
    try:
        assert config.configure_logging({config.LOG_LEVEL_ENV_VAR: "debug"}).level == logging.DEBUG
        assert config.configure_logging({config.LOG_LEVEL_ENV_VAR: "WARNING"}).level == logging.WARNING
    finally:
        config.configure_logging({})
    assert logging.getLogger("student_root").level == logging.INFO
    with pytest.raises(ValueError, match="not a log level"):
        config.configure_logging({config.LOG_LEVEL_ENV_VAR: "LOUD"})


def test_startup_logs_the_loaded_model(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="student_root")
    monkeypatch.setattr(api, "model_provider", ModelProvider(loader=load_artifacts))

    with TestClient(api.app):
        pass

    assert "Model artifacts loaded: model version 2.0.0" in caplog.text


# ============================================================
# 3. No submitted values in validation errors
# ============================================================

SECRET_NUMBER = 7.654321
SECRET_TEXT = "Zebra-Secret-XYZ"


@pytest.mark.parametrize("changes,expected", [
    ({"GPA": SECRET_NUMBER}, "GPA must be between 0 and 4."),
    ({"Attendance_Rate": 123.456789}, "Attendance_Rate must be between 0 and 100."),
    ({"Age": SECRET_TEXT}, "Age must be a number."),
    ({"Department": SECRET_TEXT}, "Department must be one of: Arts, Business, CS, Engineering, Science."),
    ({"Semester": SECRET_TEXT}, "Semester must be one of: Year 1, Year 2, Year 3, Year 4."),
    ({"GPA": float("inf")}, "GPA must be a finite number."),
    ({"GPA": None}, "GPA is required."),
])
def test_service_messages_name_the_rule_not_the_value(changes, expected):
    with pytest.raises(InvalidStudentData) as exc:
        validate_student(request(**changes))

    assert exc.value.errors == [expected]
    text = str(exc.value) + json.dumps(exc.value.field_errors)
    for value in changes.values():
        if value is not None:
            assert str(value) not in text


def test_service_type_error_does_not_show_the_object():
    with pytest.raises(InvalidStudentData) as exc:
        validate_student([SECRET_TEXT])
    assert exc.value.errors == ["Student data must be a dictionary."]


def test_api_422_from_service_path_has_no_values(client, monkeypatch):
    # Bypass the schema so the service's own validation produces the 422.
    monkeypatch.setattr(api, "assess_student",
                        lambda data: assess_student({**data, "GPA": SECRET_NUMBER, "Department": SECRET_TEXT}))
    response = client.post("/predict", json=request())

    assert response.status_code == 422
    assert str(SECRET_NUMBER) not in response.text and SECRET_TEXT not in response.text
    by_field = {d["field"]: d["message"] for d in response.json()["detail"]}
    assert by_field["GPA"] == "GPA must be between 0 and 4."


def test_api_422_from_schema_path_has_no_values(client):
    response = client.post("/predict", json=request(
        GPA=SECRET_NUMBER, Department=SECRET_TEXT, Age=SECRET_TEXT, Stress_Index=99.987654, Gender="g" * 51,
    ))

    assert response.status_code == 422
    for value in (str(SECRET_NUMBER), SECRET_TEXT, "99.987654", "g" * 51):
        assert value not in response.text


# ============================================================
# 4. Model-loading failures
# ============================================================

def failing(message="model file missing", calls=None):
    def loader():
        if calls is not None:
            calls.append(1)
        raise FileNotFoundError(message)
    return loader


def test_failure_logged_once_and_retried_at_most_every_30_seconds(caplog):
    clock, calls = FakeClock(), []
    provider = ModelProvider(loader=failing(calls=calls), clock=clock)

    assert RETRY_SECONDS == 30
    assert provider.get() is None
    for _ in range(50):                 # requests and health checks within 30 s
        clock.advance(0.5)
        assert provider.get() is None
    assert len(calls) == 1
    assert len(errors_logged(caplog)) == 1
    assert errors_logged(caplog)[0].exc_info is not None   # first failure: full traceback

    clock.advance(5)                    # 30 s after the first attempt
    assert provider.get() is None
    assert len(calls) == 2
    assert len(errors_logged(caplog)) == 1                  # same failure: not logged again


def test_a_different_failure_is_logged_again(caplog):
    clock = FakeClock()
    messages = iter(["file missing", "file corrupt"])
    provider = ModelProvider(loader=lambda: failing(next(messages))(), clock=clock)

    provider.get()
    clock.advance(RETRY_SECONDS)
    provider.get()
    assert len(errors_logged(caplog)) == 2


def test_recovery_after_the_artifact_is_restored(caplog):
    caplog.set_level(logging.INFO, logger="student_root")
    clock, calls, restored = FakeClock(), [], {"ok": False}

    def loader():
        calls.append(1)
        if not restored["ok"]:
            raise FileNotFoundError("model file missing")
        return load_artifacts()

    provider = ModelProvider(loader=loader, clock=clock)
    assert provider.get() is None

    restored["ok"] = True
    clock.advance(10)
    assert provider.get() is None            # not retried before 30 s
    clock.advance(20)
    assert provider.get() is load_artifacts()
    assert "loaded after an earlier failure" in caplog.text

    for _ in range(5):                       # success is kept: no more loading
        clock.advance(100)
        provider.get()
    assert len(calls) == 2


def test_concurrent_requests_share_one_loading_attempt():
    calls, start = [], threading.Barrier(16)

    def slow_failure():
        calls.append(1)
        time.sleep(0.2)
        raise OSError("disk unavailable")

    provider = ModelProvider(loader=slow_failure)
    results = []

    def worker():
        start.wait()
        results.append(provider.get())

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results == [None] * 16
    assert len(calls) == 1


def test_concurrent_requests_share_one_successful_load():
    calls, start = [], threading.Barrier(16)

    def slow_success():
        calls.append(1)
        time.sleep(0.2)
        return load_artifacts()

    provider = ModelProvider(loader=slow_success)
    results = []

    def worker():
        start.wait()
        results.append(provider.get())

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert all(r is load_artifacts() for r in results) and len(results) == 16
    assert len(calls) == 1


def test_api_503_while_unavailable_then_recovers(client, monkeypatch, caplog):
    clock, calls, restored = FakeClock(), [], {"ok": False}

    def loader():
        calls.append(1)
        if not restored["ok"]:
            raise FileNotFoundError("C:\\models\\dropout_model.joblib")
        return load_artifacts()

    monkeypatch.setattr(api, "model_provider", ModelProvider(loader=loader, clock=clock))

    health = client.get("/")
    assert health.status_code == 503 and health.json()["model_loaded"] is False
    assert health.headers["Retry-After"] == "30"
    for _ in range(5):
        clock.advance(1)
        response = client.post("/predict", json=request())
        assert response.status_code == 503 and response.json()["error"] == "model_unavailable"
        assert 1 <= int(response.headers["Retry-After"]) <= 30
    assert client.get("/model-info").status_code == 503
    assert len(calls) == 1 and len(errors_logged(caplog)) == 1
    assert "joblib" not in client.get("/").text

    restored["ok"] = True
    clock.advance(RETRY_SECONDS)
    assert client.get("/").json()["status"] == "healthy"
    assert client.post("/predict", json=request()).status_code == 200
    assert client.get("/model-info").status_code == 200
    assert len(calls) == 2


def test_invalid_input_with_model_down_is_still_503(client, monkeypatch):
    # Documented precedence: availability is checked before the body.
    monkeypatch.setattr(api, "model_provider", ModelProvider(loader=failing()))
    assert client.post("/predict", json=request(GPA=9)).status_code == 503


# ============================================================
# 6. /model-info contract
# ============================================================

@pytest.fixture
def report_file(tmp_path, monkeypatch):
    """Point the service at a temporary evaluation report; reset caches before and after."""

    path = tmp_path / "evaluation_report.json"
    monkeypatch.setattr(model_service, "EVALUATION_REPORT_PATH", path)
    monkeypatch.setattr(api, "_evaluation_warning_logged", False)
    model_service.load_evaluation_summary.cache_clear()
    yield path
    model_service.load_evaluation_summary.cache_clear()


def test_model_info_matches_its_schema(client):
    response = client.get("/model-info")

    assert response.status_code == 200
    info = ModelInfoResponse.model_validate(response.json())
    assert info.model_version == "2.0.0"
    assert info.evaluation is not None
    assert info.evaluation.test.roc_auc == REAL_REPORT["test"]["v2_current"]["roc_auc"]
    assert set(info.evaluation.test_baselines) == {"v1_original", "gpa_only_baseline"}


def test_model_info_schema_is_documented(client):
    spec = client.get("/openapi.json").json()
    ok = spec["paths"]["/model-info"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
    assert ok["$ref"].endswith("/ModelInfoResponse")
    schemas = spec["components"]["schemas"]
    assert {"ModelInfoResponse", "EvaluationSummary", "NumericInput", "CategoricalInput"} <= set(schemas)
    assert "evaluation" in schemas["ModelInfoResponse"]["properties"]


def drop(report, *path):
    broken = copy.deepcopy(report)
    target = broken
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    return broken


def retype(report, value, *path):
    broken = copy.deepcopy(report)
    target = broken
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return broken


@pytest.mark.parametrize("content", [
    None,                                                               # file missing
    "{truncated",                                                       # not JSON
    "[]",                                                               # wrong top-level type
    json.dumps(drop(REAL_REPORT, "test", "v2_current", "brier_score")),  # incomplete
    json.dumps(drop(REAL_REPORT, "risk_bands", "test")),
    json.dumps(drop(REAL_REPORT, "note")),
    json.dumps(retype(REAL_REPORT, "1.0.0", "model", "version")),        # other model version
    json.dumps(retype(REAL_REPORT, "high", "test", "v2_current", "roc_auc")),   # wrong type
    json.dumps(retype(REAL_REPORT, None, "data", "rows")),
], ids=["missing", "invalid-json", "not-object", "no-brier", "no-band-outcomes", "no-note",
        "other-version", "text-metric", "null-rows"])
def test_bad_evaluation_report_gives_null_not_error(client, report_file, content, caplog):
    if content is not None:
        report_file.write_text(content, encoding="utf-8")

    first = client.get("/model-info")
    second = client.get("/model-info")

    assert first.status_code == second.status_code == 200
    info = first.json()
    assert info["evaluation"] is None
    # Everything required is still there.
    assert info["model_version"] == "2.0.0" and len(info["risk_bands"]["bands"]) == 3
    assert info["inputs"]["numeric"] and info["inputs"]["categorical"]
    # One warning, not one per request.
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "valuation report" in r.getMessage()]
    assert len(warnings) == 1


def test_valid_report_copy_still_gives_evaluation(client, report_file):
    report_file.write_text(json.dumps(REAL_REPORT), encoding="utf-8")
    assert client.get("/model-info").json()["evaluation"]["test"]["roc_auc"] == REAL_REPORT["test"]["v2_current"]["roc_auc"]
