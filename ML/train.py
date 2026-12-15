"""
Reproducible training script for the Student Root dropout-risk model.

This script reproduces, step by step, what ML/training.ipynb did to build
models/dropout_model.joblib, so the model can be rebuilt from scratch with
one command and the results can be checked.

What it does
------------
1. Loads ML/DATA/student_dropout_dataset.csv.
2. Splits it 80/20 into train/test (stratified, random_state=42). This is the
   exact split the saved model was trained on.
3. Splits the training part again 80/20 into train/validation and evaluates a
   range of decision thresholds on the validation set (the test set is NOT
   used to choose the threshold).
4. Trains the final pipeline (imputation + scaling + one-hot encoding +
   class-balanced Logistic Regression) on the full 80% training split.
5. Evaluates it once on the 20% test split and writes every number to a JSON
   report.
6. Saves the newly trained model to a *candidate* path and compares it with
   the existing saved model. The existing model is never overwritten.

Usage (from the repository root)
--------------------------------
    python ML/train.py

Options:
    --model-out PATH     where to save the candidate model
                         (default: ML/models/candidate/dropout_model.joblib)
    --report-out PATH    where to save the evaluation report
                         (default: ML/reports/evaluation_report.json)
    --compare-with PATH  reference model to compare against
                         (default: ML/models/dropout_model.joblib)
    --require-match      exit with an error unless the candidate matches the
                         reference model (use this to check reproducibility)
"""

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# CONFIGURATION
# These values reproduce the saved model. Changing any of them
# produces a different model.
# ============================================================

ML_DIR = Path(__file__).resolve().parent

DATA_PATH = ML_DIR / "DATA" / "student_dropout_dataset.csv"
DEFAULT_MODEL_OUT = ML_DIR / "models" / "candidate" / "dropout_model.joblib"
DEFAULT_REPORT_OUT = ML_DIR / "reports" / "evaluation_report.json"
DEFAULT_REFERENCE_MODEL = ML_DIR / "models" / "dropout_model.joblib"

ID_COLUMN = "Student_ID"
TARGET = "Dropout"

NUMERIC_FEATURES = [
    "Age",
    "Family_Income",
    "Study_Hours_per_Day",
    "Attendance_Rate",
    "Assignment_Delay_Days",
    "Travel_Time_Minutes",
    "Stress_Index",
    "GPA",
    "Semester_GPA",
    "CGPA",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Internet_Access",
    "Part_Time_Job",
    "Scholarship",
    "Semester",
    "Department",
    "Parental_Education",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20         # share of all rows held out as the test set
VALIDATION_SIZE = 0.20   # share of the training rows used to pick a threshold

# Decision thresholds used by the prediction code (ML/src/predict.py).
HIGH_RISK_THRESHOLD = 0.60
MEDIUM_RISK_THRESHOLD = 0.40

# Thresholds evaluated on the validation set (same grid as the notebook).
THRESHOLD_GRID = np.round(np.arange(0.20, 0.81, 0.05), 2)

# Tolerance for "the retrained model matches the saved model".
MATCH_TOLERANCE = 1e-6


# ============================================================
# DATA
# ============================================================

def load_data(path=DATA_PATH):
    """Load the dataset and check that every expected column is present."""

    df = pd.read_csv(path)

    expected = [ID_COLUMN, TARGET] + NUMERIC_FEATURES + CATEGORICAL_FEATURES
    missing = [column for column in expected if column not in df.columns]

    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    return df


def split_data(df):
    """
    Return X_train, X_test, y_train, y_test and the test-set Student_IDs.

    Student_ID is dropped from the features (it is an identifier, not a
    property of the student) but kept so the split can be fingerprinted.
    """

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    test_ids = df.loc[X_test.index, ID_COLUMN]

    return X_train, X_test, y_train, y_test, test_ids


def fingerprint_ids(ids):
    """SHA-256 of the sorted IDs: identical splits give identical fingerprints."""

    joined = ",".join(str(i) for i in sorted(ids))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def fingerprint_dataframe(df):
    """
    Content fingerprint of the dataset.

    Hashes the parsed values rather than the raw file bytes, so the result
    does not change when Git converts line endings (CRLF on Windows, LF
    elsewhere).
    """

    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


# ============================================================
# MODEL
# ============================================================

def build_pipeline():
    """
    Build a fresh, unfitted pipeline.

    A new preprocessor is created on every call. (The notebook reused one
    preprocessor object across several models, so fitting a later model
    silently refitted the earlier ones.)
    """

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ])


# ============================================================
# EVALUATION HELPERS
# ============================================================

def r(value, digits=6):
    """Round for the JSON report."""

    return round(float(value), digits)


def display_path(path):
    """Path relative to the repository root when possible, else absolute (forward slashes)."""

    path = Path(path).resolve()

    try:
        path = path.relative_to(ML_DIR.parent)
    except ValueError:
        pass

    return path.as_posix()


def threshold_metrics(y_true, probability, threshold):
    """Classification metrics when students with probability >= threshold are flagged."""

    y_pred = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": r(threshold, 2),
        "accuracy": r(accuracy_score(y_true, y_pred)),
        "precision": r(precision_score(y_true, y_pred, zero_division=0)),
        "recall": r(recall_score(y_true, y_pred)),
        "f1": r(f1_score(y_true, y_pred)),
        "flagged_students": int(y_pred.sum()),
        "flagged_share": r(y_pred.mean()),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def risk_band_summary(y_true, probability):
    """How many test students fall into each risk band, and how many of them actually dropped out."""

    bands = {
        "Low": probability < MEDIUM_RISK_THRESHOLD,
        "Medium": (probability >= MEDIUM_RISK_THRESHOLD) & (probability < HIGH_RISK_THRESHOLD),
        "High": probability >= HIGH_RISK_THRESHOLD,
    }

    y_true = np.asarray(y_true)
    summary = {}

    for name, mask in bands.items():
        count = int(mask.sum())
        summary[name] = {
            "students": count,
            "actual_dropouts": int(y_true[mask].sum()),
            "observed_dropout_rate": r(y_true[mask].mean()) if count else None,
        }

    return summary


def calibration_table(y_true, probability, bins=10):
    """
    Compare the model's average predicted probability with the observed
    dropout rate in equal-width probability bins. For a well-calibrated
    model the two columns are close.
    """

    y_true = np.asarray(y_true)
    edges = np.linspace(0, 1, bins + 1)
    rows = []

    for low, high in zip(edges[:-1], edges[1:]):
        if high == 1:
            mask = (probability >= low) & (probability <= high)
        else:
            mask = (probability >= low) & (probability < high)

        if mask.sum() == 0:
            continue

        rows.append({
            "bin": f"{low:.1f}-{high:.1f}",
            "students": int(mask.sum()),
            "mean_predicted_probability": r(probability[mask].mean()),
            "observed_dropout_rate": r(y_true[mask].mean()),
        })

    return rows


# ============================================================
# MAIN TRAINING PROCEDURE
# ============================================================

def train_and_evaluate(model_out, report_out, compare_with):

    df = load_data()
    X_train, X_test, y_train, y_test, test_ids = split_data(df)

    # --------------------------------------------------------
    # 1. Choose a threshold on a validation split (not the test set)
    # --------------------------------------------------------
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    validation_model = build_pipeline().fit(X_fit, y_fit)
    val_probability = validation_model.predict_proba(X_val)[:, 1]

    validation_table = [
        threshold_metrics(y_val, val_probability, t) for t in THRESHOLD_GRID
    ]
    best_f1_row = max(validation_table, key=lambda row: row["f1"])

    # --------------------------------------------------------
    # 2. Cross-validation on the training split only
    # --------------------------------------------------------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_auc = cross_val_score(build_pipeline(), X_train, y_train, cv=cv, scoring="roc_auc")

    # --------------------------------------------------------
    # 3. Train the final model on the full training split
    # --------------------------------------------------------
    model = build_pipeline().fit(X_train, y_train)

    # --------------------------------------------------------
    # 4. Evaluate once on the held-out test split
    # --------------------------------------------------------
    test_probability = model.predict_proba(X_test)[:, 1]

    # Simple baselines, so the model's numbers have something to be compared with.
    gpa_only = LogisticRegression(class_weight="balanced").fit(X_train[["GPA"]], y_train)
    gpa_only_auc = roc_auc_score(y_test, gpa_only.predict_proba(X_test[["GPA"]])[:, 1])

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    coefficients = sorted(
        zip(preprocessor.get_feature_names_out(), classifier.coef_[0]),
        key=lambda item: -abs(item[1]),
    )

    # --------------------------------------------------------
    # 5. Save the candidate model (never the live model)
    # --------------------------------------------------------
    model_out = Path(model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_out)

    # --------------------------------------------------------
    # 6. Compare with the existing saved model
    # --------------------------------------------------------
    comparison = None
    compare_with = Path(compare_with) if compare_with else None

    if compare_with and compare_with.exists():
        reference = joblib.load(compare_with)
        reference_probability = reference.predict_proba(X_test)[:, 1]
        reference_coef = reference.named_steps["classifier"].coef_[0]

        max_probability_difference = float(np.max(np.abs(reference_probability - test_probability)))
        max_coefficient_difference = float(np.max(np.abs(reference_coef - classifier.coef_[0])))

        comparison = {
            "reference_model": display_path(compare_with),
            "max_abs_probability_difference_on_test": max_probability_difference,
            "max_abs_coefficient_difference": max_coefficient_difference,
            "same_risk_level_for_all_test_students": bool(np.array_equal(
                np.digitize(reference_probability, [MEDIUM_RISK_THRESHOLD, HIGH_RISK_THRESHOLD]),
                np.digitize(test_probability, [MEDIUM_RISK_THRESHOLD, HIGH_RISK_THRESHOLD]),
            )),
            "tolerance": MATCH_TOLERANCE,
            "matches_reference": bool(
                max_probability_difference <= MATCH_TOLERANCE
                and max_coefficient_difference <= MATCH_TOLERANCE
            ),
        }

    # --------------------------------------------------------
    # 7. Write the report
    # --------------------------------------------------------
    report = {
        "report_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": (
            "All metrics are computed by ML/train.py on the held-out test split "
            "unless stated otherwise. 'probability' values come from a "
            "class-balanced model and are NOT calibrated: they overstate the "
            "real dropout rate (see calibration_test)."
        ),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "data": {
            "path": display_path(DATA_PATH),
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "content_sha256": fingerprint_dataframe(df),
            "target": TARGET,
            "positive_class": "1 = dropped out",
            "dropout_rate": r(df[TARGET].mean()),
            "missing_values": {
                column: int(count)
                for column, count in df.isna().sum().items()
                if count > 0
            },
        },
        "split": {
            "method": "train_test_split, stratified on Dropout",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_dropout_rate": r(y_train.mean()),
            "test_dropout_rate": r(y_test.mean()),
            "test_student_ids_sha256": fingerprint_ids(test_ids),
        },
        "model": {
            "type": "sklearn Pipeline: ColumnTransformer + LogisticRegression",
            "numeric_features": NUMERIC_FEATURES,
            "numeric_preprocessing": "median imputation, then StandardScaler",
            "categorical_features": CATEGORICAL_FEATURES,
            "categorical_preprocessing": "most-frequent imputation, then OneHotEncoder(handle_unknown='ignore')",
            "excluded_columns": [ID_COLUMN],
            "classifier_params": {
                key: value
                for key, value in classifier.get_params().items()
                if key in ("C", "class_weight", "max_iter", "solver", "random_state")
            },
            "encoded_feature_count": int(len(coefficients)),
            "intercept": r(classifier.intercept_[0]),
            "coefficients_by_magnitude": [
                {"feature": name, "coefficient": r(value)} for name, value in coefficients
            ],
            "risk_levels": {
                "Low": f"probability < {MEDIUM_RISK_THRESHOLD}",
                "Medium": f"{MEDIUM_RISK_THRESHOLD} <= probability < {HIGH_RISK_THRESHOLD}",
                "High": f"probability >= {HIGH_RISK_THRESHOLD}",
            },
        },
        "validation": {
            "description": (
                "Model refit on 80% of the training split and scored on the "
                "remaining 20% to choose the decision threshold."
            ),
            "fit_rows": int(len(X_fit)),
            "validation_rows": int(len(X_val)),
            "threshold_table": validation_table,
            "best_f1_threshold": best_f1_row["threshold"],
            "configured_high_risk_threshold": HIGH_RISK_THRESHOLD,
        },
        "cross_validation_train_split": {
            "folds": 5,
            "roc_auc_per_fold": [r(v) for v in cv_auc],
            "roc_auc_mean": r(cv_auc.mean()),
            "roc_auc_std": r(cv_auc.std()),
        },
        "test": {
            "roc_auc": r(roc_auc_score(y_test, test_probability)),
            "pr_auc_average_precision": r(average_precision_score(y_test, test_probability)),
            "brier_score": r(brier_score_loss(y_test, test_probability)),
            "mean_predicted_probability": r(test_probability.mean()),
            "actual_dropout_rate": r(y_test.mean()),
            "at_configured_threshold": threshold_metrics(y_test, test_probability, HIGH_RISK_THRESHOLD),
            "at_threshold_0_5": threshold_metrics(y_test, test_probability, 0.5),
            "risk_bands": risk_band_summary(y_test, test_probability),
            "calibration_test": calibration_table(y_test, test_probability),
        },
        "baselines_test": {
            "majority_class_accuracy": r(1 - y_test.mean()),
            "gpa_only_logistic_regression_roc_auc": r(gpa_only_auc),
        },
        "comparison_with_saved_model": comparison,
        "artifacts": {
            "candidate_model": display_path(model_out),
        },
    }

    report_out = Path(report_out)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def print_summary(report):

    test = report["test"]
    at_threshold = test["at_configured_threshold"]

    print("Student Root - training complete")
    print(f"  Train / test rows        : {report['split']['train_rows']} / {report['split']['test_rows']}")
    print(f"  Test split fingerprint   : {report['split']['test_student_ids_sha256'][:16]}...")
    print(f"  Validation best-F1 thr.  : {report['validation']['best_f1_threshold']}")
    print(f"  CV ROC-AUC (train split) : {report['cross_validation_train_split']['roc_auc_mean']:.4f}"
          f" +/- {report['cross_validation_train_split']['roc_auc_std']:.4f}")
    print(f"  Test ROC-AUC             : {test['roc_auc']:.4f}")
    print(f"  Test PR-AUC              : {test['pr_auc_average_precision']:.4f}")
    print(f"  At threshold {at_threshold['threshold']}        : "
          f"precision {at_threshold['precision']:.4f}, recall {at_threshold['recall']:.4f}, "
          f"F1 {at_threshold['f1']:.4f}, accuracy {at_threshold['accuracy']:.4f}")
    print(f"  GPA-only baseline AUC    : {report['baselines_test']['gpa_only_logistic_regression_roc_auc']:.4f}")

    comparison = report["comparison_with_saved_model"]
    if comparison:
        verdict = "MATCHES" if comparison["matches_reference"] else "DIFFERS FROM"
        print(f"  Candidate {verdict} saved model "
              f"(max prob. diff {comparison['max_abs_probability_difference_on_test']:.2e})")

    print(f"  Candidate model          : {report['artifacts']['candidate_model']}")


def parse_args(argv=None):

    parser = argparse.ArgumentParser(description="Train and evaluate the Student Root dropout-risk model.")
    parser.add_argument("--model-out", default=DEFAULT_MODEL_OUT)
    parser.add_argument("--report-out", default=DEFAULT_REPORT_OUT)
    parser.add_argument("--compare-with", default=DEFAULT_REFERENCE_MODEL)
    parser.add_argument(
        "--require-match",
        action="store_true",
        help="exit with an error if the candidate does not match the reference model",
    )

    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    result = train_and_evaluate(args.model_out, args.report_out, args.compare_with)
    print_summary(result)

    comparison = result["comparison_with_saved_model"]
    if args.require_match and not (comparison and comparison["matches_reference"]):
        sys.exit(1)
