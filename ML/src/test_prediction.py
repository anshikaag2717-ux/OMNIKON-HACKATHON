"""
Manual check of predict_dropout(), including how invalid input is rejected.

Run from the repository root with either:
    python ML/src/test_prediction.py
    python -m ML.src.test_prediction
"""

import sys
from pathlib import Path

SRC_PATH = Path(__file__).resolve().parent
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from model_service import InvalidStudentData
from predict import predict_dropout


# Valid input: every value is on the dataset's scale and uses known categories.
student = {
    "Age": 20,
    "Family_Income": 30000,
    "Study_Hours_per_Day": 4,
    "Attendance_Rate": 75,
    "Assignment_Delay_Days": 3,
    "Travel_Time_Minutes": 45,
    "Stress_Index": 6,
    "GPA": 2.8,
    "Semester_GPA": 2.7,
    "CGPA": 2.75,

    "Gender": "Male",
    "Internet_Access": "Yes",
    "Part_Time_Job": "No",
    "Scholarship": "No",
    "Semester": "Year 4",
    "Department": "CS",
    "Parental_Education": "Bachelor"
}

# The values the original version of this script used: a 10-point GPA and
# categories the model has never seen. These are now rejected.
invalid_student = {
    **student,
    "GPA": 6.8,
    "Semester": 4,
    "Department": "Computer Science",
    "Parental_Education": "Graduate"
}


if __name__ == "__main__":
    print(predict_dropout(student))

    try:
        predict_dropout(invalid_student)
    except InvalidStudentData as error:
        print("\nInvalid input rejected:")
        for problem in error.errors:
            print(f"- {problem}")
