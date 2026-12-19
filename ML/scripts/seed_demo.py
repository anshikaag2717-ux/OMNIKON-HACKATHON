"""
Seed a running Student Root API with SYNTHETIC demo records.

Everything goes through the public HTTP API (the same validation, model call
and storage as the frontend), so this is also a smoke test of a deployment.
Every record is fictional and labelled as demo data: student codes start
with DEMO-, names are "Demo Student NN", advisors are DEMO-ADVISOR-NN.
Never use this against a database that holds real student information.

Usage (API running, database migrated):
    python ML/scripts/seed_demo.py                     # http://127.0.0.1:8000, 24 students
    python ML/scripts/seed_demo.py --api http://127.0.0.1:8000 --students 40 --seed 7

Students whose code already exists are skipped, so re-running is safe.
Only the standard library is used.
"""

import argparse
import json
import random
import sys
import urllib.error
import urllib.request
from datetime import date, timedelta

DEPARTMENTS = ["CS", "Engineering", "Business", "Science", "Arts"]
SEMESTERS = ["Year 1", "Year 2", "Year 3", "Year 4"]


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


def inputs(rng, profile, department, semester):
    """Synthetic model inputs; 'profile' shifts them towards more or less concerning values."""

    strain = {"low": 0.0, "mid": 0.5, "high": 1.0}[profile]
    return {
        "Age": rng.randint(18, 26),
        "Family_Income": rng.choice([None, rng.randint(20000, 160000)]),
        "Study_Hours_per_Day": round(max(0.5, rng.gauss(5 - 3 * strain, 1)), 1),
        "Attendance_Rate": round(min(100, max(40, rng.gauss(92 - 30 * strain, 6))), 1),
        "Assignment_Delay_Days": max(0, round(rng.gauss(1 + 6 * strain, 1.5))),
        "Travel_Time_Minutes": rng.randint(5, 70),
        "Stress_Index": round(min(10, max(1, rng.gauss(3 + 5 * strain, 1.2))), 1),
        "GPA": round(min(4, max(0, rng.gauss(3.4 - 1.9 * strain, 0.35))), 2),
        "Internet_Access": "No" if rng.random() < 0.15 + 0.3 * strain else "Yes",
        "Part_Time_Job": "Yes" if rng.random() < 0.2 + 0.4 * strain else "No",
        "Scholarship": "Yes" if rng.random() < 0.3 else "No",
        "Semester": semester,
        "Department": department,
        "Parental_Education": rng.choice([None, "High School", "Bachelor", "Master", "PhD"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--students", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    api = args.api.rstrip("/")
    rng = random.Random(args.seed)

    status, health = call(api, "GET", "/")
    if status != 200:
        sys.exit(f"API at {api} is not healthy (HTTP {status}): start it and load the model first.")

    created = skipped = assessments = interventions = 0
    today = date.today()
    for n in range(1, args.students + 1):
        department = DEPARTMENTS[n % len(DEPARTMENTS)]
        semester = SEMESTERS[n % len(SEMESTERS)]
        student = {"student_code": f"DEMO-{n:04d}", "name": f"Demo Student {n:02d}",
                   "department": department, "semester": semester, "enrollment_year": 2023 + n % 4}
        status, body = call(api, "POST", "/students", student)
        if status == 409:
            skipped += 1
            continue
        if status != 201:
            sys.exit(f"Creating {student['student_code']} failed: HTTP {status} {body}")
        created += 1

        profile = rng.choices(["low", "mid", "high"], weights=[5, 3, 2])[0]
        latest = None
        for _ in range(rng.choice([0, 1, 1, 2, 3])):
            status, latest = call(api, "POST", f"/students/{body['id']}/assess",
                                  {k: v for k, v in inputs(rng, profile, department, semester).items() if v is not None})
            if status != 201:
                sys.exit(f"Assessing {student['student_code']} failed: HTTP {status} {latest}")
            assessments += 1

        if latest and latest["risk_level"] in ("High", "Medium") and latest["recommendations"]:
            for rec in latest["recommendations"][: rng.choice([1, 2])]:
                due = today + timedelta(days=rng.randint(-10, 21))
                status, item = call(api, "POST", f"/students/{body['id']}/interventions", {
                    "intervention_type": rec["type"], "description": rec["description"], "priority": rec["priority"],
                    "assessment_id": latest["assessment_id"], "due_date": due.isoformat(),
                    **({"assigned_to": f"DEMO-ADVISOR-{rng.randint(1, 4):02d}"} if rng.random() < 0.7 else {}),
                })
                if status != 201:
                    sys.exit(f"Intervention for {student['student_code']} failed: HTTP {status} {item}")
                interventions += 1
                roll = rng.random()
                if roll < 0.25:
                    call(api, "PATCH", f"/interventions/{item['id']}",
                         {"status": "completed", "outcome_notes": "Demo note: synthetic outcome."})
                elif roll < 0.5:
                    call(api, "PATCH", f"/interventions/{item['id']}", {"status": "in_progress"})

    print(f"Synthetic demo data: {created} students created ({skipped} already existed), "
          f"{assessments} assessments, {interventions} interventions.")


if __name__ == "__main__":
    main()
