"""
Model-service checks (M1): Gender exclusion, prediction consistency,
calibration, risk bands, explanations and input validation.

Run from the repository root:
    python -m pytest ML/tests
"""

import json
import math

import numpy as np
import pytest

import train
from model_service import (
    InvalidStudentData,
    explain_row,
    feature_contributions,
    load_artifacts,
    relative_percentile,
    risk_band,
    score_student,
    validate_student,
)
from predict import predict_dropout
from student_risk import assess_student


BASE = {
    "Age": 21,
    "Family_Income": 35000,
    "Study_Hours_per_Day": 4,
    "Attendance_Rate": 80,
    "Assignment_Delay_Days": 2,
    "Travel_Time_Minutes": 30,
    "Stress_Index": 5.5,
    "GPA": 2.3,
    "Semester_GPA": 2.3,
    "CGPA": 2.3,
    "Gender": "Female",
    "Internet_Access": "Yes",
    "Part_Time_Job": "No",
    "Scholarship": "No",
    "Semester": "Year 2",
    "Department": "Science",
    "Parental_Education": "Bachelor",
}

ENCODED_PREFIXES = ("numerical__", "categorical__")
GENDER_WORDS = ("gender", "male", "female")


def student(**changes):
    return {**BASE, **changes}


def all_factor_text(result):
    factors = result["risk_factors"] + result["risk_reducing_factors"]
    return " ".join(f"{f['factor']} {f['feature']} {f['direction']} {f['detail']}" for f in factors)


@pytest.fixture(scope="module")
def artifacts():
    return load_artifacts()


@pytest.fixture(scope="module")
def test_split():
    df = train.load_data()
    _, X_test, _, y_test, _ = train.split_data(df)
    return X_test, y_test


# ------------------------------------------------------------
# Gender is not a model input
# ------------------------------------------------------------

def test_gender_absent_from_model_and_metadata(artifacts):
    assert "Gender" not in artifacts.model.feature_names_in_
    assert "Gender" not in artifacts.inputs
    assert "Gender" in artifacts.metadata["excluded_columns"]
    assert all("Gender" not in name for name in artifacts.coefficients)


def test_gender_does_not_change_prediction_or_explanation():
    results = [assess_student(student(Gender=g)) for g in ("Female", "Male")]
    without = dict(BASE)
    del without["Gender"]
    results.append(assess_student(without))

    for result in results[1:]:
        assert result["risk_probability"] == results[0]["risk_probability"]
        assert result["risk_factors"] == results[0]["risk_factors"]
        assert result["risk_reducing_factors"] == results[0]["risk_reducing_factors"]


def test_gender_never_appears_in_explanations():
    for gpa in (0.5, 2.3, 3.9):
        for gender in ("Female", "Male"):
            text = all_factor_text(assess_student(student(GPA=gpa, Gender=gender))).lower()
            assert not any(word in text for word in GENDER_WORDS)


# ------------------------------------------------------------
# Loading and prediction consistency
# ------------------------------------------------------------

def test_artifacts_are_consistent(artifacts):
    assert artifacts.version == train.CURRENT.version
    assert artifacts.inputs == train.CURRENT.features
    assert artifacts.risk_bands["model_version"] == artifacts.version


def test_prediction_is_deterministic():
    assert predict_dropout(student()) == predict_dropout(student())


def test_service_matches_direct_pipeline_on_test_split(artifacts, test_split):
    X_test, _ = test_split
    sample = X_test.head(200)
    direct = artifacts.model.predict_proba(sample[artifacts.inputs])[:, 1]

    for (_, row), expected in zip(sample.iterrows(), direct):
        record = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}
        assert score_student(record)["probability"] == pytest.approx(expected, abs=1e-12)


def test_response_keys_are_backwards_compatible():
    result = assess_student(student())
    assert {"risk_probability", "risk_percentage", "risk_level", "risk_factors",
            "risk_reducing_factors", "recommendations"} <= result.keys()
    assert result["risk_percentage"] == pytest.approx(result["risk_probability"] * 100, abs=0.01)


# ------------------------------------------------------------
# Calibration
# ------------------------------------------------------------

def test_probabilities_are_calibrated_on_test_split(artifacts, test_split):
    X_test, y_test = test_split
    p = artifacts.model.predict_proba(X_test[artifacts.inputs])[:, 1]

    assert abs(p.mean() - y_test.mean()) < 0.02
    assert train.expected_calibration_error(y_test, p) < 0.05


def test_calibration_beats_original_model_in_report():
    report = json.loads(train.DEFAULT_REPORT_OUT.read_text(encoding="utf-8"))
    v2, v1 = report["test"]["v2_current"], report["test"]["v1_original"]

    assert v2["brier_score"] < v1["brier_score"]
    assert v2["log_loss"] < v1["log_loss"]
    assert v2["roc_auc"] >= v1["roc_auc"] - train.MAX_ROC_AUC_DROP


# ------------------------------------------------------------
# Risk bands and relative percentile
# ------------------------------------------------------------

def test_band_cutoffs_are_ordered_and_validated(artifacts):
    bands = artifacts.bands
    assert [b["name"] for b in bands] == ["High", "Medium", "Low"]
    assert bands[0]["min_score"] > bands[1]["min_score"] > bands[2]["min_score"] == 0
    rates = [b["validation"]["observed_dropout_rate"] for b in bands]
    assert rates == sorted(rates, reverse=True)


def test_band_assignment_follows_cutoffs(artifacts):
    high, medium = artifacts.bands[0]["min_score"], artifacts.bands[1]["min_score"]

    assert risk_band(high)["name"] == "High"
    assert risk_band(high - 1e-9)["name"] == "Medium"
    assert risk_band(medium)["name"] == "Medium"
    assert risk_band(medium - 1e-9)["name"] == "Low"


def test_percentile_is_monotonic_and_bounded():
    scores = np.linspace(0, 1, 101)
    percentiles = [relative_percentile(s) for s in scores]

    assert percentiles == sorted(percentiles)
    assert 0 <= percentiles[0] and percentiles[-1] == 100.0
    assert isinstance(percentiles[50], float)


def test_band_matches_percentile_policy(artifacts):
    # Students at the High cut-off are at about the 90th percentile of the reference.
    assert relative_percentile(artifacts.bands[0]["min_score"]) == pytest.approx(90, abs=0.5)
    assert relative_percentile(artifacts.bands[1]["min_score"]) == pytest.approx(70, abs=0.5)


# ------------------------------------------------------------
# Explanations
# ------------------------------------------------------------

def find(factors, feature):
    return next((f for f in factors if f["feature"] == feature), None)


def test_low_gpa_increases_risk_with_direction():
    result = assess_student(student(GPA=0.8))
    gpa = find(result["risk_factors"], "GPA")

    assert gpa is not None
    assert gpa["effect"] == "increases risk"
    assert gpa["direction"] == "below average"
    assert "below the training average" in gpa["detail"]


def test_high_gpa_reduces_risk_with_direction():
    result = assess_student(student(GPA=3.9))
    gpa = find(result["risk_reducing_factors"], "GPA")

    assert gpa is not None and gpa["direction"] == "above average"
    assert find(result["risk_factors"], "GPA") is None


def test_higher_attendance_reduces_and_delays_increase_risk():
    result = assess_student(student(Attendance_Rate=98, Assignment_Delay_Days=7))

    assert find(result["risk_reducing_factors"], "Attendance_Rate")["direction"] == "above average"
    assert find(result["risk_factors"], "Assignment_Delay_Days")["direction"] == "above average"


def test_categorical_factor_uses_readable_label():
    result = assess_student(student(Internet_Access="No"))
    factor = find(result["risk_factors"], "Internet_Access")

    assert factor["factor"] == "No internet access"


def test_no_encoded_names_and_associational_wording():
    for changes in ({}, {"GPA": 0.5}, {"GPA": 3.9, "Internet_Access": "No"}, {"Semester": "Year 1"}):
        result = assess_student(student(**changes))
        text = all_factor_text(result)

        assert not any(prefix in text for prefix in ENCODED_PREFIXES)
        for factor in result["risk_factors"] + result["risk_reducing_factors"]:
            assert factor["effect"] in ("increases risk", "reduces risk")
            assert "associated with" in factor["detail"]
            assert "cause" not in factor["detail"].lower()


def test_contributions_add_up_to_log_odds_difference(artifacts):
    row, _, _ = validate_student(student(GPA=1.2, Internet_Access="No"))
    contributions = feature_contributions(row)
    probability = score_student(student(GPA=1.2, Internet_Access="No"))["probability"]

    baseline = artifacts.intercept + sum(
        sum(meta["training_frequency"][c] * artifacts.coefficients[f"categorical__{name}_{c}"]
            for c in meta["categories"])
        for name, meta in artifacts.categorical.items()
    )
    log_odds = math.log(probability / (1 - probability))

    assert sum(c["contribution"] for c in contributions) == pytest.approx(log_odds - baseline, abs=1e-9)


def test_imputed_inputs_are_not_explained():
    result = assess_student(student(Family_Income=None, Stress_Index=None))

    assert set(result["imputed_inputs"]) == {"Family_Income", "Stress_Index"}
    features = {f["feature"] for f in result["risk_factors"] + result["risk_reducing_factors"]}
    assert not features & {"Family_Income", "Stress_Index"}


def test_recommendations_still_follow_risk_factors():
    result = assess_student(student(GPA=0.8, Attendance_Rate=55, Stress_Index=9))
    titles = {r["title"] for r in result["recommendations"]}

    assert {"Academic mentoring", "Attendance intervention", "Wellbeing support"} <= titles


# ------------------------------------------------------------
# Invalid input handling
# ------------------------------------------------------------

@pytest.mark.parametrize("changes, message", [
    ({"Department": "Computer Science"}, "Department must be one of"),
    ({"Department": "cs"}, "Department must be one of"),
    ({"Semester": 4}, "Semester must be one of"),
    ({"GPA": 6.8}, "GPA must be between 0 and 4"),
    ({"GPA": -1}, "GPA must be between 0 and 4"),
    ({"Attendance_Rate": 500}, "Attendance_Rate must be between 0 and 100"),
    ({"Age": "20"}, "Age must be a number"),
    ({"Age": True}, "Age must be a number"),
    ({"GPA": float("inf")}, "GPA must be a finite number"),
    ({"GPA": None}, "GPA is required"),
    ({"Internet_Access": None}, "Internet_Access is required"),
])
def test_invalid_values_are_rejected(changes, message):
    with pytest.raises(InvalidStudentData) as error:
        predict_dropout(student(**changes))

    assert any(message in e for e in error.value.errors)


def test_missing_required_field_is_rejected():
    data = dict(BASE)
    del data["Attendance_Rate"]

    with pytest.raises(InvalidStudentData, match="Attendance_Rate is required"):
        predict_dropout(data)


def test_all_problems_are_reported_together():
    with pytest.raises(InvalidStudentData) as error:
        predict_dropout(student(GPA=9, Department="IT", Semester="Year 5"))

    assert len(error.value.errors) == 3


def test_non_dict_input_is_rejected():
    with pytest.raises(InvalidStudentData):
        predict_dropout(["not", "a", "dict"])


def test_values_missing_in_training_data_may_be_omitted():
    data = student(Family_Income=None, Parental_Education=None)
    del data["Study_Hours_per_Day"]

    result = predict_dropout(data)
    assert set(result["imputed_inputs"]) == {"Family_Income", "Study_Hours_per_Day", "Parental_Education"}


def test_missing_category_is_imputed_with_training_mode(artifacts):
    # Regression test: a missing category must be imputed (not treated as unknown).
    mode = artifacts.categorical["Parental_Education"]["imputation_value"]

    assert predict_dropout(student(Parental_Education=None))["risk_probability"] == \
        predict_dropout(student(Parental_Education=mode))["risk_probability"]


def test_outside_training_range_gives_warning_not_error():
    result = predict_dropout(student(Travel_Time_Minutes=120))

    assert any("Travel_Time_Minutes" in w for w in result["input_warnings"])


def test_unused_fields_are_ignored():
    assert predict_dropout(student(Semester_GPA=None, CGPA=None, Unknown_Field="x")) == \
        predict_dropout(student())
