"""
Contract checks that apply to the whole API and need NO database server
(M3 Stage 5 audit fixes):

  * every route rejects query parameters it does not accept (422 extra_forbidden),
    without echoing the value and before the database is used;
  * those errors are reported together with body errors (every problem at
    once), and an unavailable model still answers 503 first;
  * a path with no endpoint (404) and an unsupported method (405, with Allow)
    get the standard error body;
  * /docs states that the API is demo-only, unauthenticated, and that CORS
    is not access control.

A stub session fails the test if a request reaches the database.
"""

import pytest
from fastapi.testclient import TestClient

from API import main as api
from API.db.database import get_db
from API.model_state import ModelProvider
from API.schemas import EXAMPLE_REQUEST

ID = "3f1c3c4e-8f0e-4c55-9b38-6a1e7f6c2d11"
ERROR_KEYS = {"error", "message", "detail"}
SECRET = "SECRET-QUERY-VALUE-5521"


class UnusedSession:
    """Fails the test if a route touches the database."""

    def __getattr__(self, name):
        raise AssertionError(f"database used for a rejected request (session.{name})")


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


def operations():
    """(method, path with ids filled in, declared query parameter names) for every documented route."""
    spec = api.app.openapi()
    for path, ops in spec["paths"].items():
        for method, op in ops.items():
            query = {p["name"] for p in op.get("parameters", []) if p["in"] == "query"}
            yield method.upper(), path.replace("{student_id}", ID).replace("{assessment_id}", ID) \
                .replace("{intervention_id}", ID), query


ALL_OPERATIONS = sorted(operations())
NO_QUERY_OPERATIONS = [(m, p) for m, p, q in ALL_OPERATIONS if not q]


def body_for(method, path):
    if method not in ("POST", "PATCH"):
        return None
    return EXAMPLE_REQUEST if path in ("/predict", f"/students/{ID}/assess") else {}


def assert_unknown_query(response, *names):
    assert response.status_code == 422, response.text
    payload = response.json()
    assert set(payload) == ERROR_KEYS and payload["error"] == "invalid_input"
    found = {d["field"]: d["type"] for d in payload["detail"]}
    for name in names:
        assert found.get(name) == "extra_forbidden", payload
    assert SECRET not in response.text


def test_the_routes_without_query_parameters_are_the_expected_ones():
    # Guards the parametrised tests below against silently covering nothing.
    assert {p for _, p in NO_QUERY_OPERATIONS} >= {
        "/", "/model-info", "/predict", f"/students/{ID}", f"/students/{ID}/assess",
        f"/assessments/{ID}", f"/interventions/{ID}", f"/students/{ID}/interventions",
    }
    assert ("PATCH", f"/interventions/{ID}") in NO_QUERY_OPERATIONS
    assert ("DELETE", f"/students/{ID}") in NO_QUERY_OPERATIONS


@pytest.mark.parametrize("method,path", NO_QUERY_OPERATIONS)
def test_route_without_query_parameters_rejects_any(client, method, path):
    response = client.request(method, path, params={"probe": SECRET}, json=body_for(method, path))
    assert_unknown_query(response, "probe")


@pytest.mark.parametrize("method,path,query", [op for op in ALL_OPERATIONS if op[2]])
def test_list_route_rejects_unknown_query_parameter(client, method, path, query):
    assert "probe" not in query
    assert_unknown_query(client.request(method, path, params={"probe": SECRET}), "probe")


def test_every_unknown_parameter_is_named_once(client):
    response = client.get(f"/interventions/{ID}?b={SECRET}&a=1&b=2")
    assert_unknown_query(response, "a", "b")
    assert sorted(d["field"] for d in response.json()["detail"]) == ["a", "b"]


@pytest.mark.parametrize("method,path,body,body_fields", [
    ("POST", "/predict", {**EXAMPLE_REQUEST, "GPA": 9, "bogus": 1}, {"GPA", "bogus"}),
    ("POST", "/students", {"student_code": "", "bogus": 1}, {"student_code", "bogus"}),
    ("PATCH", f"/students/{ID}", {"bogus": 1}, {"bogus"}),
    ("POST", f"/students/{ID}/interventions", {"priority": "urgent"}, {"priority", "description"}),
    ("PATCH", f"/interventions/{ID}", {"status": "done"}, {"status"}),
])
def test_query_and_body_errors_are_reported_together(client, method, path, body, body_fields):
    response = client.request(method, path, params={"probe": SECRET}, json=body)
    assert_unknown_query(response, "probe")
    fields = {d["field"] for d in response.json()["detail"]}
    assert body_fields <= fields, fields


def test_unavailable_model_is_503_even_with_an_unknown_query_parameter(client, monkeypatch):
    def fail():
        raise FileNotFoundError("C:\\models\\dropout_model.joblib")

    monkeypatch.setattr(api, "model_provider", ModelProvider(loader=fail))
    for response in (client.post("/predict", params={"x": SECRET}, json=EXAMPLE_REQUEST),
                     client.get("/model-info", params={"x": SECRET}),
                     client.post(f"/students/{ID}/assess", params={"x": SECRET}, json=EXAMPLE_REQUEST)):
        assert response.status_code == 503, response.text
        assert response.json()["error"] == "model_unavailable"
        assert SECRET not in response.text


def test_predict_unknown_query_parameter_points_to_model_info(client):
    response = client.post(f"/predict?debug={SECRET}", json=EXAMPLE_REQUEST)
    assert_unknown_query(response, "debug")
    assert "/model-info" in response.json()["detail"][0]["message"]


def test_routes_still_work_without_query_parameters(client):
    assert client.get("/").status_code == 200
    assert client.post("/predict", json=EXAMPLE_REQUEST).status_code == 200


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_documentation_pages_are_not_affected(client, path):
    assert client.get(path, params={"x": "1"}).status_code == 200


@pytest.mark.parametrize("path", ["/nope", "/students/x/y/z", "/assessments/" + ID + "/extra", "/STUDENTS"])
def test_unknown_path_uses_the_error_body(client, path):
    response = client.get(path)
    assert response.status_code == 404
    assert response.json() == {"error": "not_found", "message": "No endpoint at this path (see /docs).", "detail": []}


@pytest.mark.parametrize("method,path,allow", [
    ("PUT", "/students", "GET, POST"),
    ("DELETE", "/students", "GET, POST"),
    ("PATCH", f"/assessments/{ID}", "GET"),
    ("PUT", f"/assessments/{ID}", "GET"),
    ("DELETE", f"/assessments/{ID}", "GET"),
    ("DELETE", f"/interventions/{ID}", "GET, PATCH"),
    ("POST", "/interventions", "GET"),
    ("GET", "/predict", "POST"),
])
def test_unsupported_method_uses_the_error_body_and_keeps_allow(client, method, path, allow):
    response = client.request(method, path, json={})
    assert response.status_code == 405
    assert response.json()["error"] == "method_not_allowed"
    assert set(response.json()) == ERROR_KEYS and response.json()["detail"] == []
    assert {m.strip() for m in response.headers["allow"].split(",")} == {m.strip() for m in allow.split(",")}


def test_error_codes_are_documented():
    enum = api.app.openapi()["components"]["schemas"]["ErrorResponse"]["properties"]["error"]["enum"]
    assert {"not_found", "method_not_allowed", "invalid_input"} <= set(enum)


def test_docs_say_demo_only_and_that_cors_is_not_access_control():
    description = api.app.openapi()["info"]["description"]
    assert "no authentication" in description
    assert "synthetic data only" in description
    assert "not access control" in description
