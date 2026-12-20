"""
Advisor triage features against real PostgreSQL (M3 Stage 6):

  * GET /students: search (q), latest-risk filter, sort=risk, and the
    latest_assessment / open_interventions fields on each item;
  * GET /dashboard/summary: counts by latest risk band, assessments and
    interventions, with no student details.

Each test runs in a rolled-back transaction (see pg_support.py), so the
counts start from an empty schema. Needs TEST_DATABASE_URL.
"""

from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from API import main as api
from API.db.database import get_db
from API.schemas import EXAMPLE_REQUEST

import pg_support


pytestmark = pytest.mark.postgres

TEST_URL = pg_support.require_test_database()

HIGH = dict(EXAMPLE_REQUEST)
LOW = {**EXAMPLE_REQUEST, "GPA": 3.8, "Attendance_Rate": 95, "Stress_Index": 2, "Assignment_Delay_Days": 0,
       "Study_Hours_per_Day": 6, "Family_Income": 60000}


@pytest.fixture(scope="module")
def engine():
    yield from pg_support.migrated_engine(TEST_URL)


@pytest.fixture
def client(engine):
    with pg_support.rolled_back_session(engine) as session:
        def override():
            yield session

        api.app.dependency_overrides[get_db] = override
        try:
            with TestClient(api.app, raise_server_exceptions=False) as c:
                yield c
        finally:
            api.app.dependency_overrides.pop(get_db, None)


def student(client, code, name="Test Student", **extra):
    body = {"student_code": code, "name": name, "department": "CS", "semester": "Year 2", "enrollment_year": 2024, **extra}
    response = client.post("/students", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def assess(client, student_id, inputs):
    response = client.post(f"/students/{student_id}/assess", json=inputs)
    assert response.status_code == 201, response.text
    return response.json()


def intervene(client, student_id, **extra):
    body = {"intervention_type": "academic_support", "description": "Weekly mentoring.", "priority": "High", **extra}
    response = client.post(f"/students/{student_id}/interventions", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def codes(response):
    assert response.status_code == 200, response.text
    return [item["student_code"] for item in response.json()["items"]]


# ------------------------------------------------------------
# Student list: latest assessment and open interventions
# ------------------------------------------------------------

def test_list_items_carry_latest_assessment_and_open_interventions(client):
    a = student(client, "T-A")
    b = student(client, "T-B")
    assess(client, a["id"], LOW)
    newest = assess(client, a["id"], HIGH)
    intervene(client, a["id"])
    done = intervene(client, a["id"])
    assert client.patch(f"/interventions/{done['id']}", json={"status": "completed"}).status_code == 200

    items = {i["student_code"]: i for i in client.get("/students").json()["items"]}
    latest = items["T-A"]["latest_assessment"]
    assert latest["id"] == newest["assessment_id"]                 # newest, not the first
    assert latest["risk_level"] == newest["risk_level"] == "High"
    assert latest["risk_probability"] == newest["risk_probability"]
    assert latest["relative_risk_percentile"] == newest["relative_risk_percentile"]
    assert latest["model_version"] == newest["model_version"]
    assert set(latest) == {"id", "risk_level", "risk_probability", "relative_risk_percentile",
                           "model_version", "assessment_date"}     # no factors or inputs in the list
    assert items["T-A"]["open_interventions"] == 1                 # the completed one is not open
    assert items["T-B"]["latest_assessment"] is None
    assert items["T-B"]["open_interventions"] == 0
    assert items["T-A"]["open_intervention_advisors"] == []        # the open one is unassigned
    assert items["T-B"]["open_intervention_advisors"] == []


def test_list_items_name_advisors_of_open_interventions_only(client):
    a = student(client, "T-ADV")
    intervene(client, a["id"], assigned_to="Rahul Mehta")
    intervene(client, a["id"], assigned_to="Dr. Neha Kapoor")
    intervene(client, a["id"], assigned_to="Rahul Mehta")          # listed once
    intervene(client, a["id"])                                     # unassigned: not listed
    done = intervene(client, a["id"], assigned_to="Sneha Kulkarni")
    assert client.patch(f"/interventions/{done['id']}", json={"status": "completed"}).status_code == 200

    item = client.get("/students", params={"q": "T-ADV"}).json()["items"][0]
    assert item["open_interventions"] == 4
    assert item["open_intervention_advisors"] == ["Dr. Neha Kapoor", "Rahul Mehta"]   # sorted, closed excluded


def test_single_student_response_is_unchanged(client):
    s = student(client, "T-ONE")
    assert "latest_assessment" not in client.get(f"/students/{s['id']}").json()


# ------------------------------------------------------------
# Search
# ------------------------------------------------------------

def test_search_matches_code_or_name_case_insensitively(client):
    student(client, "CS-2026-001", name="Asha Rao")
    student(client, "ME-2026-002", name="Bilal Khan")
    student(client, "CS-2026-003", name="Chen Wei")
    assert codes(client.get("/students?q=cs-2026")) == ["CS-2026-001", "CS-2026-003"]
    assert codes(client.get("/students?q=KHAN")) == ["ME-2026-002"]
    assert codes(client.get("/students?q=%20rao%20")) == ["CS-2026-001"]   # trimmed
    response = client.get("/students?q=zzz")
    assert codes(response) == [] and response.json()["total"] == 0


@pytest.mark.parametrize("text", ["%", "_", "\\"])
def test_search_treats_wildcards_literally(client, text):
    student(client, "PLAIN-1", name="Plain Name")
    student(client, "UNDER_1", name="Per % cent \\ back")
    expected = ["UNDER_1"]
    assert codes(client.get("/students", params={"q": text})) == expected


def test_search_combines_with_other_filters_and_pagination(client):
    for i in range(5):
        student(client, f"SRCH-{i}", name="Same Name", semester="Year 1" if i % 2 else "Year 3")
    response = client.get("/students?q=srch&semester=Year%203&limit=2")
    assert codes(response) == ["SRCH-0", "SRCH-2"] and response.json()["total"] == 3
    assert codes(client.get("/students?q=srch&semester=Year%203&limit=2&offset=2")) == ["SRCH-4"]


@pytest.mark.parametrize("value", ["", "   ", "x" * 101, "a\x00b"])
def test_invalid_search_is_422_without_echo(client, value):
    response = client.get("/students", params={"q": value})
    assert response.status_code == 422, response.text
    assert response.json()["detail"][0]["field"] == "q"
    if len(value.strip()) > 3:
        assert value not in response.text


# ------------------------------------------------------------
# Latest-risk filter and risk ordering
# ------------------------------------------------------------

def test_risk_level_filter_uses_the_latest_assessment_only(client):
    was_high = student(client, "R-WAS-HIGH")
    high = student(client, "R-HIGH")
    student(client, "R-NONE")
    assess(client, was_high["id"], HIGH)
    assess(client, was_high["id"], LOW)                             # now Low
    assess(client, high["id"], HIGH)

    assert codes(client.get("/students?risk_level=High")) == ["R-HIGH"]
    assert codes(client.get("/students?risk_level=Low")) == ["R-WAS-HIGH"]
    assert codes(client.get("/students?risk_level=not_assessed")) == ["R-NONE"]
    assert client.get("/students?risk_level=Medium").json()["total"] == 0
    assert client.get("/students?risk_level=high").status_code == 422


def test_sort_by_risk_puts_highest_first_and_unassessed_last(client):
    low = student(client, "A-LOW")
    student(client, "B-NONE")
    high = student(client, "C-HIGH")
    student(client, "D-NONE")
    assess(client, low["id"], LOW)
    assess(client, high["id"], HIGH)
    assert codes(client.get("/students?sort=risk")) == ["C-HIGH", "A-LOW", "B-NONE", "D-NONE"]
    assert codes(client.get("/students")) == ["A-LOW", "B-NONE", "C-HIGH", "D-NONE"]   # default: code
    assert codes(client.get("/students?sort=risk&limit=1&offset=1")) == ["A-LOW"]
    assert client.get("/students?sort=name").status_code == 422


# ------------------------------------------------------------
# Dashboard summary
# ------------------------------------------------------------

def test_summary_of_an_empty_database(client):
    response = client.get("/dashboard/summary")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total_students"] == body["assessed_students"] == body["total_assessments"] == 0
    assert body["latest_risk_levels"] == {"High": 0, "Medium": 0, "Low": 0, "not_assessed": 0}
    assert body["interventions_by_status"] == {"planned": 0, "in_progress": 0, "completed": 0, "cancelled": 0}
    assert body["open_interventions"] == body["overdue_interventions"] == 0
    assert body["unassigned_open_interventions"] == 0
    assert body["open_interventions_by_priority"] == {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}


def test_summary_counts(client):
    a = student(client, "SUM-A", name="Secret Name A")
    b = student(client, "SUM-B")
    student(client, "SUM-C")
    assess(client, a["id"], HIGH)
    assess(client, a["id"], LOW)                                     # a's latest is Low
    assess(client, b["id"], HIGH)
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    intervene(client, a["id"], due_date=yesterday, assigned_to="ADVISOR-01", outcome_notes="Private note")
    intervene(client, a["id"], due_date=tomorrow, priority="Critical")
    intervene(client, b["id"], status="in_progress", due_date=yesterday, priority="Low")
    closed = intervene(client, b["id"], due_date=yesterday)
    assert client.patch(f"/interventions/{closed['id']}", json={"status": "cancelled"}).status_code == 200

    body = client.get("/dashboard/summary").json()
    assert body["total_students"] == 3
    assert body["assessed_students"] == 2
    assert body["latest_risk_levels"] == {"High": 1, "Medium": 0, "Low": 1, "not_assessed": 1}
    assert body["total_assessments"] == 3
    assert body["interventions_by_status"] == {"planned": 2, "in_progress": 1, "completed": 0, "cancelled": 1}
    assert body["open_interventions"] == 3
    assert body["overdue_interventions"] == 2                        # open and due yesterday (not the cancelled one)
    assert body["unassigned_open_interventions"] == 2
    assert body["open_interventions_by_priority"] == {"Critical": 1, "High": 1, "Medium": 0, "Low": 1}
    for private in ("SUM-A", "Secret Name A", "Private note", "ADVISOR-01", a["id"]):
        assert private not in client.get("/dashboard/summary").text


def test_summary_rejects_query_parameters(client):
    response = client.get("/dashboard/summary?x=1")
    assert response.status_code == 422 and response.json()["detail"][0]["type"] == "extra_forbidden"


# ------------------------------------------------------------
# Intervention lists: state filter and due-date order
# ------------------------------------------------------------

def test_intervention_state_filter_and_due_sort(client):
    s = student(client, "ST-1")
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    later = (date.today() + timedelta(days=10)).isoformat()
    soon = (date.today() + timedelta(days=2)).isoformat()
    overdue = intervene(client, s["id"], description="overdue", due_date=yesterday)
    undated = intervene(client, s["id"], description="undated")
    late = intervene(client, s["id"], description="later", due_date=later, status="in_progress")
    early = intervene(client, s["id"], description="soon", due_date=soon)
    done = intervene(client, s["id"], description="done", due_date=yesterday)
    assert client.patch(f"/interventions/{done['id']}", json={"status": "completed"}).status_code == 200

    def ids(url):
        response = client.get(url)
        assert response.status_code == 200, response.text
        return [i["id"] for i in response.json()["items"]]

    assert set(ids("/interventions?state=open")) == {overdue["id"], undated["id"], late["id"], early["id"]}
    assert ids("/interventions?state=closed") == [done["id"]]
    assert ids("/interventions?state=overdue") == [overdue["id"]]            # the completed one is not overdue
    assert ids(f"/students/{s['id']}/interventions?state=overdue") == [overdue["id"]]
    assert ids("/interventions?state=open&sort=due") == [overdue["id"], early["id"], late["id"], undated["id"]]
    assert ids("/interventions")[0] == done["id"]                             # default: newest first
    assert client.get("/interventions?state=late").status_code == 422
    assert client.get("/interventions?sort=priority").status_code == 422
