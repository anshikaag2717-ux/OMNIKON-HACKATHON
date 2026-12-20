"""
Manual check of the full assessment pipeline (prediction, explanation,
recommendations) on example students.

Run from the repository root with either:
    python ML/src/test_student_risk.py
    python -m ML.src.test_student_risk
"""

import sys
from pathlib import Path

# The modules in ML/src import each other by bare name (e.g. `from predict
# import ...`), so ML/src must be on the import path. This mirrors
# ML/API/main.py and works regardless of the current working directory.
SRC_PATH = Path(__file__).resolve().parent
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from student_risk import assess_student


# All categorical values below are categories the model was trained on.

# Original README example: weak academics plus several risk signals.
high_risk_student = {
    "Age": 20,
    "Family_Income": 30000,
    "Study_Hours_per_Day": 4,
    "Attendance_Rate": 65,
    "Assignment_Delay_Days": 6,
    "Travel_Time_Minutes": 80,
    "Stress_Index": 8,
    "GPA": 1.5,
    "Semester_GPA": 1.8,
    "CGPA": 2.0,

    "Gender": "Male",
    "Internet_Access": "No",
    "Part_Time_Job": "No",
    "Scholarship": "No",
    "Semester": "Year 4",
    "Department": "CS",
    "Parental_Education": "Master"
}

# Same risk signals, but strong academics (GPA on the dataset's 0-4 scale).
strong_academics_student = {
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


def print_assessment(title, student):

    result = assess_student(student)

    print("\n==============================")
    print(f"  {title}")
    print("==============================")

    print(f"\nRisk Probability : {result['risk_probability']}")
    print(f"Risk Percentage  : {result['risk_percentage']}%")
    print(f"Risk Level       : {result['risk_level']}")

    print("\nRisk Factors:")

    for factor in result["risk_factors"]:
        print(
            f"- {factor['factor']} "
            f"({factor['importance']})"
        )

    print("\nRisk Reducing Factors:")

    for factor in result["risk_reducing_factors"]:
        print(
            f"- {factor['factor']} "
            f"({factor['importance']})"
        )

    print("\nRecommendations:")

    for recommendation in result["recommendations"]:
        print(
            f"\n[{recommendation['priority']}] "
            f"{recommendation['title']}"
        )

        print(f"  Factor: {recommendation['factor']}")
        print(f"  Action: {recommendation['description']}")


if __name__ == "__main__":
    print_assessment("HIGH-RISK STUDENT (GPA 1.5)", high_risk_student)
    print_assessment("STRONG ACADEMICS (GPA 3.5)", strong_academics_student)
