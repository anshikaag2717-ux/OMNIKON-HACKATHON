"""
M0 reproducibility checks.

Run from the repository root:
    python -m pytest ML/tests
"""

import json

import joblib
import numpy as np
import pytest

import train


README_EXAMPLE = {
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
    "Parental_Education": "Master",
}


@pytest.fixture(scope="module")
def data():
    return train.load_data()


@pytest.fixture(scope="module")
def split(data):
    return train.split_data(data)


@pytest.fixture(scope="module")
def saved_model():
    return joblib.load(train.DEFAULT_REFERENCE_MODEL)


# ------------------------------------------------------------
# Data and split
# ------------------------------------------------------------

def test_dataset_has_expected_shape(data):
    assert data.shape == (10000, 19)
    assert set(data[train.TARGET].unique()) == {0, 1}


def test_split_is_reproducible(data, split):
    *_, test_ids_first = split
    *_, test_ids_second = train.split_data(data)

    assert train.fingerprint_ids(test_ids_first) == train.fingerprint_ids(test_ids_second)


def test_split_sizes_and_stratification(split):
    X_train, X_test, y_train, y_test, _ = split

    assert (len(X_train), len(X_test)) == (8000, 2000)
    assert int(y_test.sum()) == 471      # stratified: same dropout rate as the full data
    assert train.ID_COLUMN not in X_train.columns


def test_split_matches_committed_report(data, split):
    """The split and dataset fingerprints must match the committed evaluation report."""

    if not train.DEFAULT_REPORT_OUT.exists():
        pytest.skip("No evaluation report yet; run ML/train.py first.")

    report = json.loads(train.DEFAULT_REPORT_OUT.read_text(encoding="utf-8"))
    *_, test_ids = split

    assert report["split"]["test_student_ids_sha256"] == train.fingerprint_ids(test_ids)
    assert report["data"]["content_sha256"] == train.fingerprint_dataframe(data)


# ------------------------------------------------------------
# Saved model
# ------------------------------------------------------------

def test_saved_model_loads_with_expected_inputs(saved_model):
    expected = set(train.NUMERIC_FEATURES + train.CATEGORICAL_FEATURES)

    assert set(saved_model.feature_names_in_) == expected
    assert hasattr(saved_model, "predict_proba")


def test_saved_model_was_trained_on_recovered_split(saved_model, split):
    """The scaler statistics of the saved model equal those of our training split."""

    X_train, *_ = split
    scaler = saved_model.named_steps["preprocessor"].named_transformers_["numerical"].named_steps["scaler"]

    assert int(np.ravel(scaler.n_samples_seen_)[0]) == len(X_train)
    assert np.allclose(scaler.mean_[train.NUMERIC_FEATURES.index("GPA")], X_train["GPA"].mean())


def test_retrained_model_matches_saved_model(saved_model, split):
    X_train, X_test, y_train, _, _ = split
    retrained = train.build_pipeline().fit(X_train, y_train)

    assert np.allclose(
        retrained.predict_proba(X_test)[:, 1],
        saved_model.predict_proba(X_test)[:, 1],
        atol=train.MATCH_TOLERANCE,
    )


def test_build_pipeline_returns_independent_objects():
    first, second = train.build_pipeline(), train.build_pipeline()

    assert first.named_steps["preprocessor"] is not second.named_steps["preprocessor"]


# ------------------------------------------------------------
# Existing prediction pipeline (must keep working unchanged)
# ------------------------------------------------------------

def test_assess_student_readme_example():
    from student_risk import assess_student

    result = assess_student(README_EXAMPLE)

    assert result["risk_probability"] == pytest.approx(0.9351, abs=1e-4)
    assert result["risk_level"] == "High"
    assert {"risk_factors", "risk_reducing_factors", "recommendations"} <= result.keys()


def test_api_predict_endpoint():
    from fastapi.testclient import TestClient
    from API.main import app

    client = TestClient(app)

    assert client.get("/").status_code == 200

    response = client.post("/predict", json=README_EXAMPLE)
    assert response.status_code == 200
    assert response.json()["risk_level"] == "High"
