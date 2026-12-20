"""
Manual check of explain_prediction().

Run from the repository root with either:
    python ML/src/test_explain_model.py
    python -m ML.src.test_explain_model
"""

import sys
from pathlib import Path

SRC_PATH = Path(__file__).resolve().parent
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from Explain_model import explain_prediction


student = {
    "Age": 20,
    "Family_Income": 30000,
    "Study_Hours_per_Day": 4,
    "Attendance_Rate": 65,
    "Assignment_Delay_Days": 6,
    "Travel_Time_Minutes": 80,
    "Stress_Index": 8,
    "GPA": 3.5,
    "Semester_GPA": 3.8,
    "CGPA": 4.0,

    "Gender": "Male",
    "Internet_Access": "No",
    "Part_Time_Job": "No",
    "Scholarship": "No",
    "Semester": "Year 4",
    "Department": "CS",
    "Parental_Education": "Master"
}


result = explain_prediction(student)

print("\nRisk Probability:")
print(result["risk_probability"])

print("\nRisk Level:")
print(result["risk_level"])

print("\nFactors Increasing Risk:")
for factor in result["risk_increasing_factors"]:
    print(f"- [{factor['importance']}] {factor['detail']}")

print("\nFactors Reducing Risk:")
for factor in result["risk_reducing_factors"]:
    print(f"- [{factor['importance']}] {factor['detail']}")

print(f"\n{result['explanation_note']}")