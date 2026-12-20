"""
Reproducibility checks: the data split, the live (V2) model and the archived
original (V1) model can all be rebuilt exactly from ML/train.py.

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
    "Travel_Time_Minutes": 80,  # the original (pre-M2) README example; outside the training range -> warning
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
def live_model():
    return joblib.load(train.LIVE_MODEL)


@pytest.fixture(scope="module")
def report():
    if not train.DEFAULT_REPORT_OUT.exists():
        pytest.skip("No evaluation report yet; run ML/train.py first.")
    return json.loads(train.DEFAULT_REPORT_OUT.read_text(encoding="utf-8"))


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
    assert int(y_test.sum()) == 471
    assert train.ID_COLUMN not in X_train.columns


def test_split_matches_committed_report(data, split, report):
    *_, test_ids = split

    assert report["split"]["test_student_ids_sha256"] == train.fingerprint_ids(test_ids)
    assert report["data"]["content_sha256"] == train.fingerprint_dataframe(data)


# ------------------------------------------------------------
# Live model (V2)
# ------------------------------------------------------------

def test_live_model_inputs_are_the_v2_features(live_model):
    assert list(live_model.feature_names_in_) == train.V2.features
    assert "Gender" not in live_model.feature_names_in_


def test_live_model_was_trained_on_recovered_split(live_model, split):
    X_train, *_ = split
    scaler = live_model.named_steps["preprocessor"].named_transformers_["numerical"].named_steps["scaler"]

    assert int(np.ravel(scaler.n_samples_seen_)[0]) == len(X_train)
    assert np.allclose(scaler.mean_[train.V2.numeric.index("GPA")], X_train["GPA"].mean())


def test_retrained_model_matches_live_model(live_model, split):
    X_train, X_test, y_train, _, _ = split
    retrained = train.fit_model(train.CURRENT, X_train, y_train)

    assert np.allclose(
        train.predict_scores(retrained, train.CURRENT, X_test),
        train.predict_scores(live_model, train.CURRENT, X_test),
        atol=train.MATCH_TOLERANCE,
    )


def test_report_records_reproducible_match_and_passed_checks(report):
    assert report["model"]["version"] == train.CURRENT.version
    assert report["comparison_with_live_model"]["matches_reference"] is True
    assert all(report["promotion_checks"].values())


# ------------------------------------------------------------
# Archived original model (V1)
# ------------------------------------------------------------

def test_archived_v1_model_is_preserved_and_reproducible(split):
    X_train, X_test, y_train, _, _ = split
    archived = joblib.load(train.V1_ARCHIVE)
    retrained = train.fit_model(train.V1_LEGACY, X_train, y_train)

    assert "Gender" in archived.feature_names_in_
    assert np.allclose(
        train.predict_scores(retrained, train.V1_LEGACY, X_test),
        archived.predict_proba(X_test[list(archived.feature_names_in_)])[:, 1],
        atol=train.MATCH_TOLERANCE,
    )


def test_build_pipeline_returns_independent_objects():
    first, second = train.build_pipeline(), train.build_pipeline()

    assert first.named_steps["preprocessor"] is not second.named_steps["preprocessor"]


# ------------------------------------------------------------
# Existing prediction pipeline and API keep working
# ------------------------------------------------------------

def test_assess_student_readme_example():
    from student_risk import assess_student

    result = assess_student(README_EXAMPLE)

    assert result["risk_level"] == "High"
    assert 0.5 < result["risk_probability"] < 1
    # Original response keys are still present.
    assert {"risk_probability", "risk_percentage", "risk_level", "risk_factors",
            "risk_reducing_factors", "recommendations"} <= result.keys()


def test_api_predict_endpoint():
    from fastapi.testclient import TestClient
    from API.main import app

    client = TestClient(app)

    assert client.get("/").status_code == 200

    response = client.post("/predict", json=README_EXAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert body["risk_level"] == "High"
    assert body["model_version"] == train.CURRENT.version
