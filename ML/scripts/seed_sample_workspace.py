"""
Seed a running Student Root API with the fictional SAMPLE WORKSPACE.

The sample workspace is a fixed roster of fictional students and advisors
used to show the product locally. The names are invented, the student IDs
(e.g. SR26CSE001) follow an institutional style but belong to no one, and
there are no contact details or other personal identifiers. Never run this
against a database that holds real student information.

Everything goes through the public HTTP API, with the same validation, risk
model and storage as the frontend. Every risk band therefore comes from the
real model scoring the fictional inputs below; nothing is written into the
database directly and no prediction is made up.

Re-running is safe (idempotent):
  * a student whose ID already exists is never changed;
  * if that existing student has no assessments and no interventions (an
    earlier run stopped right after creating it), its sample history is added;
  * otherwise the student is skipped, so no assessment or intervention is
    created twice.

Usage (API running, database migrated):
    python ML/scripts/seed_sample_workspace.py
    python ML/scripts/seed_sample_workspace.py --api http://127.0.0.1:8000

Only the standard library is used. Assessment dates are set by the server
(the time of seeding), so a student's history spans minutes, not months.
"""

import argparse
import json
import random
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta

# Department shown on the student record -> (code used in the student ID,
# the risk model's Department category). The model only knows five broad
# departments, so each programme is mapped to the nearest one.
DEPARTMENTS = {
    "Computer Science": ("CSE", "CS"),
    "Information Technology": ("IT", "CS"),
    "Electronics and Communication": ("ECE", "Engineering"),
    "Mechanical Engineering": ("ME", "Engineering"),
    "Business Administration": ("BBA", "Business"),
    "Applied Sciences": ("AS", "Science"),
}

# Fictional advisors (mentors). Each department has one mentor, so a
# student's interventions are consistently assigned to the same person.
ADVISORS = {
    "Computer Science": "Dr. Neha Kapoor",
    "Information Technology": "Rahul Mehta",
    "Electronics and Communication": "Priyanka Nair",
    "Mechanical Engineering": "Ankit Malhotra",
    "Business Administration": "Sneha Kulkarni",
    "Applied Sciences": "Sneha Kulkarni",
}

# Year of study -> year of enrolment for the 2026-27 academic year.
YEARS = {"Year 1": 2026, "Year 2": 2025, "Year 3": 2024, "Year 4": 2023}

# The fixed fictional roster: (name, department, year of study, roll number,
# assessment history from oldest to newest). Each history entry is an input
# profile ("low", "mid" or "high" academic strain); the model decides the band.
ROSTER = [
    ("Aarav Sharma", "Computer Science", "Year 1", 1, ["mid", "high"]),
    ("Ananya Verma", "Computer Science", "Year 1", 2, ["low"]),
    ("Rohan Gupta", "Computer Science", "Year 2", 14, ["high", "mid"]),
    ("Priya Singh", "Computer Science", "Year 3", 23, ["low", "low"]),
    ("Ishita Agarwal", "Computer Science", "Year 4", 7, ["mid"]),
    ("Aditya Mishra", "Computer Science", "Year 2", 31, ["high"]),
    ("Kavya Nair", "Information Technology", "Year 1", 5, ["low"]),
    ("Arjun Malhotra", "Information Technology", "Year 2", 23, ["high", "high"]),
    ("Meera Iyer", "Information Technology", "Year 3", 11, ["mid", "low"]),
    ("Siddharth Kapoor", "Information Technology", "Year 4", 19, []),
    ("Vihaan Reddy", "Information Technology", "Year 1", 27, ["mid"]),
    ("Diya Joshi", "Information Technology", "Year 3", 3, ["low"]),
    ("Karan Pillai", "Electronics and Communication", "Year 1", 14, ["high"]),
    ("Saanvi Chatterjee", "Electronics and Communication", "Year 2", 8, ["low", "low"]),
    ("Nikhil Desai", "Electronics and Communication", "Year 3", 22, ["high", "mid", "low"]),
    ("Pooja Banerjee", "Electronics and Communication", "Year 4", 16, ["mid"]),
    ("Yash Patel", "Electronics and Communication", "Year 2", 35, []),
    ("Tanvi Rao", "Electronics and Communication", "Year 1", 29, ["low"]),
    ("Harsh Bhat", "Mechanical Engineering", "Year 1", 9, ["mid", "high"]),
    ("Riya Menon", "Mechanical Engineering", "Year 2", 12, ["low"]),
    ("Kabir Saxena", "Mechanical Engineering", "Year 3", 4, ["high"]),
    ("Aisha Sinha", "Mechanical Engineering", "Year 4", 25, ["low", "mid"]),
    ("Neel Chauhan", "Mechanical Engineering", "Year 2", 18, ["mid"]),
    ("Isha Das", "Mechanical Engineering", "Year 3", 30, ["low"]),
    ("Dev Bose", "Business Administration", "Year 1", 6, ["low"]),
    ("Nandini Khanna", "Business Administration", "Year 2", 21, ["high", "mid"]),
    ("Manav Pandey", "Business Administration", "Year 3", 13, ["mid"]),
    ("Tara Tiwari", "Business Administration", "Year 4", 2, ["low"]),
    ("Varun Thakur", "Business Administration", "Year 1", 17, []),
    ("Rhea Fernandes", "Applied Sciences", "Year 1", 10, ["mid"]),
    ("Aryan Hegde", "Applied Sciences", "Year 2", 15, ["high"]),
    ("Lakshmi Dutta", "Applied Sciences", "Year 3", 20, ["low", "low"]),
    ("Pranav Shetty", "Applied Sciences", "Year 4", 8, ["mid", "high"]),
    ("Zoya Ahmed", "Computer Science", "Year 3", 41, ["low"]),
    ("Omkar Kulkarni", "Mechanical Engineering", "Year 4", 33, []),
    ("Gauri Mehta", "Information Technology", "Year 2", 38, ["mid", "mid"]),
]

COMPLETED_NOTES = [
    "Met with the student twice; agreed a weekly study plan and a check-in after mid-semester exams.",
    "Student attended the recommended sessions and reports feeling more on track.",
    "Attendance discussed with the student; a follow-up meeting is booked for next month.",
    "Referred to the department's peer tutoring group; first sessions attended.",
]
CANCELLED_NOTES = [
    "Closed after review: the student is already supported through another programme.",
    "Not needed after discussion with the student; to be revisited at the next assessment.",
]


def student_id(name, department, year, roll):
    code, _ = DEPARTMENTS[department]
    return f"SR{YEARS[year] % 100:02d}{code}{roll:03d}"


def call(api, method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(api + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            text = resp.read()
            return resp.status, json.loads(text) if text else None
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"null")


def ok(status, body, expected, what):
    if status != expected:
        sys.exit(f"{what} failed: HTTP {status} {body}")
    return body


def inputs(rng, profile, model_department, year):
    """Fictional model inputs; the profile shifts them towards more or less concerning values."""

    strain = {"low": 0.0, "mid": 0.65, "high": 1.0}[profile]
    values = {
        "Age": {"Year 1": 18, "Year 2": 19, "Year 3": 20, "Year 4": 21}[year] + rng.randint(0, 2),
        "Study_Hours_per_Day": round(max(0.5, rng.gauss(5 - 3 * strain, 0.8)), 1),
        "Attendance_Rate": round(min(100, max(45, rng.gauss(92 - 30 * strain, 5))), 1),
        "Assignment_Delay_Days": max(0, round(rng.gauss(1 + 6 * strain, 1.2))),
        "Travel_Time_Minutes": rng.randint(10, 75),
        "Stress_Index": round(min(10, max(1, rng.gauss(3 + 5 * strain, 1.0))), 1),
        "GPA": round(min(4, max(0.5, rng.gauss(3.4 - 1.9 * strain, 0.3))), 2),
        "Internet_Access": "No" if rng.random() < 0.1 + 0.3 * strain else "Yes",
        "Part_Time_Job": "Yes" if rng.random() < 0.15 + 0.4 * strain else "No",
        "Scholarship": "Yes" if rng.random() < 0.3 else "No",
        "Semester": year,
        "Department": model_department,
    }
    if rng.random() < 0.7:
        values["Family_Income"] = rng.randint(25000, 150000)
    if rng.random() < 0.7:
        values["Parental_Education"] = rng.choice(["High School", "Bachelor", "Master", "PhD"])
    return values


def find_student(api, code):
    status, body = call(api, "GET", "/students?" + urllib.parse.urlencode({"q": code, "limit": 5}))
    ok(status, body, 200, f"Looking up {code}")
    return next((s for s in body["items"] if s["student_code"] == code), None)


def has_history(api, sid):
    _, assessments = call(api, "GET", f"/students/{sid}/assessments?limit=1")
    _, interventions = call(api, "GET", f"/students/{sid}/interventions?limit=1")
    return assessments["total"] > 0 or interventions["total"] > 0


def seed_history(api, rng, sid, code, department, year, history, counts):
    """Assessments in order (oldest first); interventions for High/Medium results."""

    _, model_department = DEPARTMENTS[department]
    advisor = ADVISORS[department]
    today = date.today()
    for index, profile in enumerate(history):
        latest = index == len(history) - 1
        result = ok(*call(api, "POST", f"/students/{sid}/assess", inputs(rng, profile, model_department, year)),
                    201, f"Assessing {code}")
        counts["assessments"] += 1
        if result["risk_level"] not in ("High", "Medium") or not result["recommendations"]:
            continue
        if not latest and rng.random() < 0.3:
            continue
        for rec in result["recommendations"][: (rng.choice([1, 2]) if latest else 1)]:
            body = {
                "intervention_type": rec["type"], "description": rec["description"], "priority": rec["priority"],
                "assessment_id": result["assessment_id"],
                "due_date": (today + timedelta(days=rng.randint(-14, 28) if latest else rng.randint(-60, -20))).isoformat(),
            }
            if rng.random() < 0.85:
                body["assigned_to"] = advisor
            item = ok(*call(api, "POST", f"/students/{sid}/interventions", body), 201, f"Intervention for {code}")
            counts["interventions"] += 1
            roll = rng.random()
            if not latest:   # support linked to an older assessment has been closed since
                change = ({"status": "cancelled", "outcome_notes": rng.choice(CANCELLED_NOTES)} if roll < 0.25
                          else {"status": "completed", "outcome_notes": rng.choice(COMPLETED_NOTES)})
            elif roll < 0.15:
                change = {"status": "completed", "outcome_notes": rng.choice(COMPLETED_NOTES)}
            elif roll < 0.5:
                change = {"status": "in_progress"}
            else:
                change = None   # stays planned
            if change:
                ok(*call(api, "PATCH", f"/interventions/{item['id']}", change), 200, f"Updating intervention for {code}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    api = args.api.rstrip("/")

    status, health = call(api, "GET", "/")
    if status != 200 or not (health or {}).get("model_loaded"):
        sys.exit(f"API at {api} is not ready (HTTP {status}): start it with the model loaded.")

    counts = {"created": 0, "completed": 0, "skipped": 0, "assessments": 0, "interventions": 0}
    for name, department, year, roll, history in ROSTER:
        code = student_id(name, department, year, roll)
        # One generator per student: the same inputs on every run, whatever was skipped before.
        rng = random.Random(f"student-root-sample:{code}")
        record = {"student_code": code, "name": name, "department": department,
                  "semester": year, "enrollment_year": YEARS[year]}
        status, body = call(api, "POST", "/students", record)
        if status == 201:
            counts["created"] += 1
            sid = body["id"]
        elif status == 409:
            existing = find_student(api, code)
            if existing is None or not history or has_history(api, existing["id"]):
                counts["skipped"] += 1
                continue
            counts["completed"] += 1
            sid = existing["id"]
        else:
            sys.exit(f"Creating {code} failed: HTTP {status} {body}")
        seed_history(api, rng, sid, code, department, year, history, counts)

    print(f"Sample workspace (fictional records): {counts['created']} students created, "
          f"{counts['completed']} existing students completed, {counts['skipped']} already present; "
          f"{counts['assessments']} assessments and {counts['interventions']} interventions added.")


if __name__ == "__main__":
    main()
