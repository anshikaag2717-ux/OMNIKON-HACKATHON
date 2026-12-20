"""
Reproducible training script for the Student Root dropout-risk model.

Two model configurations are defined here:

* ``V1_LEGACY``: the original model (all 17 inputs including Gender and all
  three GPA columns, class-balanced Logistic Regression). Kept so it can be
  rebuilt and compared; its artifact is archived in models/archive/.
* ``V2``: the current model (M1). Gender, Semester_GPA and CGPA removed,
  ordinary (unweighted) Logistic Regression, whose probabilities are
  calibrated. Evidence for these choices: reports/m1_experiments.json.

What a training run does
------------------------
1. Loads ML/DATA/student_dropout_dataset.csv and makes the fixed 80/20
   stratified train/test split (random_state=42), the same split as M0.
2. Computes 5-fold cross-validated ("out-of-fold") scores on the training
   split. These are used to set the risk-band cut-offs and the percentile
   reference, so the test set is never used for any choice.
3. Fits the final V2 model on the whole training split, plus the V1 model and
   a GPA-only baseline for comparison.
4. Evaluates all three once on the held-out test split (ranking, calibration,
   alert-capacity metrics, risk bands, and a Gender fairness audit).
5. Writes, into a *candidate* folder, the model, ``feature_metadata.json``
   (everything inference needs to validate and explain inputs) and
   ``risk_bands.json``; writes ``reports/evaluation_report.json``.
6. With ``--promote``: runs the promotion checks and, only if they all pass,
   archives the live model and copies the candidate artifacts into
   ``ML/models/``.

Usage (from the repository root)
--------------------------------
    python ML/train.py                     # train + evaluate, live model untouched
    python ML/train.py --require-match     # also fail unless candidate == live model
    python ML/train.py --promote           # replace the live model if all checks pass
"""

import argparse
import hashlib
import json
import platform
import shutil
import sys
from dataclasses import dataclass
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
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# PATHS
# ============================================================

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent

DATA_PATH = ML_DIR / "DATA" / "student_dropout_dataset.csv"

MODELS_DIR = ML_DIR / "models"
LIVE_MODEL = MODELS_DIR / "dropout_model.joblib"
LIVE_METADATA = MODELS_DIR / "feature_metadata.json"
LIVE_RISK_BANDS = MODELS_DIR / "risk_bands.json"
ARCHIVE_DIR = MODELS_DIR / "archive"
V1_ARCHIVE = ARCHIVE_DIR / "dropout_model_v1.joblib"

CANDIDATE_DIR = MODELS_DIR / "candidate"
DEFAULT_REPORT_OUT = ML_DIR / "reports" / "evaluation_report.json"

# Backwards-compatible names used by M0 code and tests.
DEFAULT_MODEL_OUT = CANDIDATE_DIR / "dropout_model.joblib"
DEFAULT_REFERENCE_MODEL = LIVE_MODEL


# ============================================================
# DATA CONFIGURATION
# ============================================================

ID_COLUMN = "Student_ID"
TARGET = "Dropout"

ALL_NUMERIC = [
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

ALL_CATEGORICAL = [
    "Gender",
    "Internet_Access",
    "Part_Time_Job",
    "Scholarship",
    "Semester",
    "Department",
    "Parental_Education",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Plausible real-world limits. Inputs outside these are rejected at
# prediction time; inputs inside them but outside the training data's range
# are accepted with a warning.
VALID_RANGES = {
    "Age": (14, 80),
    "Family_Income": (0, 10_000_000),
    "Study_Hours_per_Day": (0, 24),
    "Attendance_Rate": (0, 100),
    "Assignment_Delay_Days": (0, 365),
    "Travel_Time_Minutes": (0, 600),
    "Stress_Index": (1, 10),
    "GPA": (0, 4),
    "Semester_GPA": (0, 4),
    "CGPA": (0, 4),
}

# Advisor-facing names. The numeric labels are also the keys used by
# src/recommendation.py, so they must not change casually.
NUMERIC_LABELS = {
    "Age": "Age",
    "Family_Income": "Family income",
    "Study_Hours_per_Day": "Study hours",
    "Attendance_Rate": "Attendance",
    "Assignment_Delay_Days": "Assignment delays",
    "Travel_Time_Minutes": "Travel time",
    "Stress_Index": "Stress level",
    "GPA": "GPA",
    "Semester_GPA": "Semester GPA",
    "CGPA": "CGPA",
}

NUMERIC_UNITS = {
    "Age": "years",
    "Family_Income": "",
    "Study_Hours_per_Day": "hours/day",
    "Attendance_Rate": "%",
    "Assignment_Delay_Days": "days",
    "Travel_Time_Minutes": "minutes",
    "Stress_Index": "on a 1-10 scale",
    "GPA": "on a 0-4 scale",
    "Semester_GPA": "on a 0-4 scale",
    "CGPA": "on a 0-4 scale",
}

CATEGORY_LABELS = {
    "Internet_Access": {"Yes": "Has internet access", "No": "No internet access"},
    "Part_Time_Job": {"Yes": "Part-time job", "No": "No part-time job"},
    "Scholarship": {"Yes": "Scholarship", "No": "No scholarship"},
    "Semester": {f"Year {i}": f"Year {i} student" for i in range(1, 5)},
    "Department": {d: f"{d} department" for d in ["Arts", "Business", "CS", "Engineering", "Science"]},
    "Parental_Education": {
        "High School": "Parent education: high school",
        "Bachelor": "Parent education: bachelor's",
        "Master": "Parent education: master's",
        "PhD": "Parent education: PhD",
    },
    "Gender": {"Female": "Female", "Male": "Male"},
}

CATEGORY_GROUP_LABELS = {
    "Internet_Access": "Internet access",
    "Part_Time_Job": "Part-time job",
    "Scholarship": "Scholarship",
    "Semester": "Year of study",
    "Department": "Department",
    "Parental_Education": "Parental education",
    "Gender": "Gender",
}


@dataclass(frozen=True)
class ModelConfig:
    """Everything that defines one trained model."""

    version: str
    numeric: tuple
    categorical: tuple
    class_weight: object  # "balanced" or None
    description: str

    @property
    def features(self):
        return list(self.numeric) + list(self.categorical)


V1_LEGACY = ModelConfig(
    version="1.0.0",
    numeric=tuple(ALL_NUMERIC),
    categorical=tuple(ALL_CATEGORICAL),
    class_weight="balanced",
    description="Original model (M0): all inputs incl. Gender, class-balanced Logistic Regression.",
)

V2 = ModelConfig(
    version="2.0.0",
    numeric=tuple(c for c in ALL_NUMERIC if c not in ("Semester_GPA", "CGPA")),
    categorical=tuple(c for c in ALL_CATEGORICAL if c != "Gender"),
    class_weight=None,
    description=(
        "M1 model: Gender removed; Semester_GPA and CGPA removed (redundant with GPA); "
        "unweighted Logistic Regression so the predicted probabilities are calibrated."
    ),
)

CURRENT = V2

EXCLUDED_COLUMNS = {
    ID_COLUMN: "identifier, not a student characteristic",
    "Gender": "removed to avoid using a protected attribute; used only for the fairness audit",
    "Semester_GPA": "almost identical to GPA/CGPA (correlation 0.96-0.999); adds no predictive value",
    "CGPA": "almost identical to GPA/Semester_GPA (correlation 0.96-0.999); adds no predictive value",
}

# Backwards-compatible names: the features of the current model.
NUMERIC_FEATURES = list(CURRENT.numeric)
CATEGORICAL_FEATURES = list(CURRENT.categorical)


# ============================================================
# RISK-BAND POLICY
# Bands are defined by advisor capacity (share of students, ranked by
# score), not by round probability numbers. Cut-offs are computed from
# out-of-fold training scores. See docs/MODEL_CARD.md for the reasoning.
# ============================================================

RISK_BAND_POLICY = [
    {
        "name": "High",
        "label": "High priority",
        "top_share": 0.10,
        "suggested_action": "Contact proactively: advisor outreach recommended.",
    },
    {
        "name": "Medium",
        "label": "Elevated",
        "top_share": 0.30,
        "suggested_action": "Check in or monitor at the next routine contact.",
    },
    {
        "name": "Low",
        "label": "Standard",
        "top_share": 1.00,
        "suggested_action": "No additional action from the model; normal advising continues.",
    },
]

PERCENTILE_GRID_SIZE = 1001
CAPACITY_COUNTS = [10, 20, 50, 100, 200]
CAPACITY_SHARES = [0.05, 0.10, 0.20, 0.30]

# Promotion checks: the candidate must not be materially worse than V1.
MAX_ROC_AUC_DROP = 0.005
MATCH_TOLERANCE = 1e-6


# ============================================================
# DATA
# ============================================================

def load_data(path=DATA_PATH):
    """Load the dataset and check that every expected column is present."""

    df = pd.read_csv(path)

    expected = [ID_COLUMN, TARGET] + ALL_NUMERIC + ALL_CATEGORICAL
    missing = [column for column in expected if column not in df.columns]

    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    return df


def split_data(df):
    """
    Fixed train/test split. Returns X_train, X_test, y_train, y_test, test_ids.

    X contains every candidate input column (including Gender); each model
    selects only the columns in its configuration, so Gender is available
    for the fairness audit but never reaches the V2 model.
    """

    X = df[ALL_NUMERIC + ALL_CATEGORICAL]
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
    """Content fingerprint of the parsed data (independent of line endings)."""

    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


def cv_splitter():
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


# ============================================================
# MODEL
# ============================================================

def build_pipeline(config=CURRENT):
    """
    Build a fresh, unfitted pipeline for a configuration.

    Preprocessing is part of the pipeline, so training and prediction always
    apply exactly the same steps. The ColumnTransformer selects only the
    configured columns; any other column passed in (e.g. Gender) is dropped.
    """

    transformers = [(
        "numerical",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]),
        list(config.numeric),
    )]

    if config.categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            list(config.categorical),
        ))

    return Pipeline([
        ("preprocessor", ColumnTransformer(transformers)),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight=config.class_weight,
            random_state=RANDOM_STATE,
        )),
    ])


GPA_ONLY = ModelConfig(
    version="baseline",
    numeric=("GPA",),
    categorical=(),
    class_weight=None,
    description="GPA-only Logistic Regression baseline.",
)


def model_frame(config, X):
    """
    Only the columns a configuration uses, in its order. Models are fitted on
    exactly these columns, so a column outside the configuration (e.g.
    Gender for V2) is not even an input the model accepts.
    """

    return X[config.features]


def fit_model(config, X_train, y_train):
    return build_pipeline(config).fit(model_frame(config, X_train), y_train)


def predict_scores(model, config, X):
    return model.predict_proba(model_frame(config, X))[:, 1]


def out_of_fold_scores(config, X_train, y_train):
    """5-fold cross-validated scores: each student is scored by a model that never saw them."""

    return cross_val_predict(
        build_pipeline(config), model_frame(config, X_train), y_train,
        cv=cv_splitter(), method="predict_proba",
    )[:, 1]


# ============================================================
# METRICS
# ============================================================

def r(value, digits=6):
    """Round for the JSON report."""

    return None if value is None else round(float(value), digits)


def display_path(path):
    """Path relative to the repository root when possible, else absolute."""

    path = Path(path).resolve()

    try:
        path = path.relative_to(REPO_ROOT)
    except ValueError:
        pass

    return path.as_posix()


def flag_metrics(y_true, flagged):
    """Metrics when the students in ``flagged`` (boolean array) are the ones contacted."""

    y_true = np.asarray(y_true)
    flagged = np.asarray(flagged).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, flagged, labels=[0, 1]).ravel()

    return {
        "flagged_students": int(flagged.sum()),
        "flagged_share": r(flagged.mean()),
        "precision": r(precision_score(y_true, flagged, zero_division=0)),
        "recall": r(recall_score(y_true, flagged, zero_division=0)),
        "f1": r(f1_score(y_true, flagged, zero_division=0)),
        "accuracy": r(accuracy_score(y_true, flagged)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def capacity_metrics(y_true, scores):
    """Precision and recall if an advisor can review only the top-k ranked students."""

    y_true = np.asarray(y_true)
    order = np.argsort(-scores, kind="stable")
    total_positive = y_true.sum()
    rows = []

    sizes = [(f"top_{k}", k) for k in CAPACITY_COUNTS]
    sizes += [(f"top_{int(s * 100)}pct", int(round(s * len(y_true)))) for s in CAPACITY_SHARES]

    for name, k in sizes:
        top = y_true[order[:k]]
        rows.append({
            "capacity": name,
            "students_reviewed": int(k),
            "dropouts_found": int(top.sum()),
            "precision": r(top.mean()),
            "recall": r(top.sum() / total_positive),
        })

    return rows


def calibration_table(y_true, probability, bins=10):
    """Mean predicted probability vs observed dropout rate in equal-width bins."""

    y_true = np.asarray(y_true)
    edges = np.linspace(0, 1, bins + 1)
    rows = []

    for low, high in zip(edges[:-1], edges[1:]):
        upper = probability <= high if high == 1 else probability < high
        mask = (probability >= low) & upper

        if mask.sum() == 0:
            continue

        rows.append({
            "bin": f"{low:.1f}-{high:.1f}",
            "students": int(mask.sum()),
            "mean_predicted_probability": r(probability[mask].mean()),
            "observed_dropout_rate": r(y_true[mask].mean()),
        })

    return rows


def expected_calibration_error(y_true, probability, bins=10):
    """Weighted average gap between predicted and observed rates across bins."""

    table = calibration_table(y_true, probability, bins)
    n = len(probability)

    return sum(
        row["students"] / n * abs(row["mean_predicted_probability"] - row["observed_dropout_rate"])
        for row in table
    )


def score_metrics(y_true, probability):
    """Ranking and probability-quality metrics."""

    return {
        "roc_auc": r(roc_auc_score(y_true, probability)),
        "pr_auc_average_precision": r(average_precision_score(y_true, probability)),
        "brier_score": r(brier_score_loss(y_true, probability)),
        "log_loss": r(log_loss(y_true, probability)),
        "expected_calibration_error_10_bins": r(expected_calibration_error(y_true, probability)),
        "mean_predicted_probability": r(np.mean(probability)),
        "actual_dropout_rate": r(np.mean(y_true)),
    }


# ============================================================
# RISK BANDS AND PERCENTILES
# ============================================================

def build_risk_bands(oof_scores, y_train):
    """
    Turn the capacity policy into score cut-offs using out-of-fold training
    scores, and describe each band's validation behaviour.
    """

    y_train = np.asarray(y_train)
    bands = []
    upper_cutoff = None

    for policy in RISK_BAND_POLICY:
        share = policy["top_share"]

        if share >= 1.0:
            min_score = 0.0
        else:
            min_score = float(np.quantile(oof_scores, 1 - share))

        in_band = oof_scores >= min_score
        if upper_cutoff is not None:
            in_band &= oof_scores < upper_cutoff

        bands.append({
            **policy,
            "min_score": r(min_score, 6),
            "validation": {
                "students": int(in_band.sum()),
                "share": r(in_band.mean()),
                "dropouts": int(y_train[in_band].sum()),
                "observed_dropout_rate": r(y_train[in_band].mean()),
                "share_of_all_dropouts": r(y_train[in_band].sum() / y_train.sum()),
            },
        })
        upper_cutoff = min_score

    return bands


def assign_band(scores, bands):
    """Band name for each score (bands are ordered from highest to lowest)."""

    scores = np.asarray(scores)
    result = np.full(scores.shape, bands[-1]["name"], dtype=object)

    for band in reversed(bands):
        result[scores >= band["min_score"]] = band["name"]

    return result


def percentile_grid(oof_scores):
    """Quantiles of the reference score distribution, for relative-risk percentiles."""

    return [r(q, 6) for q in np.quantile(oof_scores, np.linspace(0, 1, PERCENTILE_GRID_SIZE))]


def band_summary(y_true, bands_assigned, band_names):
    y_true = np.asarray(y_true)
    summary = {}

    for name in band_names:
        mask = bands_assigned == name
        count = int(mask.sum())
        summary[name] = {
            "students": count,
            "share": r(mask.mean()),
            "actual_dropouts": int(y_true[mask].sum()),
            "observed_dropout_rate": r(y_true[mask].mean()) if count else None,
            "share_of_all_dropouts": r(y_true[mask].sum() / y_true.sum()),
        }

    return summary


# ============================================================
# FAIRNESS AUDIT (Gender used for measurement only)
# ============================================================

def fairness_by_group(y_true, scores, flagged, groups):
    y_true, scores, flagged, groups = map(np.asarray, (y_true, scores, flagged, groups))
    result = {}

    for group in sorted(pd.unique(groups)):
        mask = groups == group
        y, s, f = y_true[mask], scores[mask], flagged[mask].astype(int)
        negatives = (y == 0).sum()

        result[str(group)] = {
            "students": int(mask.sum()),
            "actual_dropout_rate": r(y.mean()),
            "mean_score": r(s.mean()),
            "roc_auc": r(roc_auc_score(y, s)),
            "flagged_share": r(f.mean()),
            "recall_true_positive_rate": r(recall_score(y, f, zero_division=0)),
            "false_positive_rate": r(((f == 1) & (y == 0)).sum() / negatives) if negatives else None,
            "precision": r(precision_score(y, f, zero_division=0)),
        }

    values = list(result.values())
    if len(values) == 2:
        a, b = values
        result["absolute_gaps"] = {
            key: r(abs(a[key] - b[key]))
            for key in ("flagged_share", "recall_true_positive_rate", "false_positive_rate",
                        "precision", "roc_auc", "mean_score")
        }

    return result


# ============================================================
# METADATA FOR INFERENCE
# ============================================================

def build_feature_metadata(config, model, X_train):
    """
    Everything the prediction service needs to validate inputs and explain
    predictions, derived from the fitted model and the training split.
    """

    preprocessor = model.named_steps["preprocessor"]
    num_pipe = preprocessor.named_transformers_["numerical"]
    imputer, scaler = num_pipe.named_steps["imputer"], num_pipe.named_steps["scaler"]

    numeric = []
    for i, column in enumerate(config.numeric):
        values = X_train[column]
        numeric.append({
            "name": column,
            "label": NUMERIC_LABELS[column],
            "unit": NUMERIC_UNITS[column],
            "valid_range": list(VALID_RANGES[column]),
            "training_range": [r(values.min(), 4), r(values.max(), 4)],
            "training_mean": r(scaler.mean_[i], 6),
            "training_std": r(scaler.scale_[i], 6),
            "imputation_value": r(imputer.statistics_[i], 6),
            "missing_allowed": bool(values.isna().any()),
        })

    categorical = []
    if config.categorical:
        cat_pipe = preprocessor.named_transformers_["categorical"]
        encoder = cat_pipe.named_steps["encoder"]
        cat_imputer = cat_pipe.named_steps["imputer"]

        for i, column in enumerate(config.categorical):
            filled = X_train[column].fillna(cat_imputer.statistics_[i])
            frequencies = filled.value_counts(normalize=True)
            categories = [str(c) for c in encoder.categories_[i]]

            categorical.append({
                "name": column,
                "label": CATEGORY_GROUP_LABELS[column],
                "categories": categories,
                "category_labels": {c: CATEGORY_LABELS[column][c] for c in categories},
                "training_frequency": {c: r(frequencies.get(c, 0.0), 6) for c in categories},
                "imputation_value": str(cat_imputer.statistics_[i]),
                "missing_allowed": bool(X_train[column].isna().any()),
            })

    return {
        "model_version": config.version,
        "description": config.description,
        "model_inputs": config.features,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "excluded_columns": {
            column: reason for column, reason in EXCLUDED_COLUMNS.items()
            if column not in config.features
        },
        "ignored_request_fields": ["Gender"],
        "explanation_method": (
            "Per-feature contribution to the log-odds relative to the average "
            "training student: coefficient x standardised value for numeric "
            "features; the student's category coefficient minus the "
            "frequency-weighted average category coefficient for categorical "
            "features."
        ),
    }


# ============================================================
# MAIN TRAINING PROCEDURE
# ============================================================

def train_and_evaluate(candidate_dir=CANDIDATE_DIR, report_out=DEFAULT_REPORT_OUT,
                       compare_with=LIVE_MODEL):

    df = load_data()
    X_train, X_test, y_train, y_test, test_ids = split_data(df)
    gender_test = df.loc[X_test.index, "Gender"].to_numpy()

    # 1. Out-of-fold training scores (validation evidence for bands/percentiles)
    oof = out_of_fold_scores(CURRENT, X_train, y_train)
    bands = build_risk_bands(oof, y_train)
    band_names = [b["name"] for b in bands]
    flag_band_names = [b["name"] for b in bands if b["top_share"] < 1.0]

    # 2. Final models on the full training split
    model = fit_model(CURRENT, X_train, y_train)
    legacy = fit_model(V1_LEGACY, X_train, y_train)
    gpa_only = fit_model(GPA_ONLY, X_train, y_train)

    # 3. Test-set evaluation (used once, for reporting only)
    p_v2 = predict_scores(model, CURRENT, X_test)
    p_v1 = predict_scores(legacy, V1_LEGACY, X_test)
    p_gpa = predict_scores(gpa_only, GPA_ONLY, X_test)

    test_bands = assign_band(p_v2, bands)
    flagged_v2 = np.isin(test_bands, flag_band_names)
    high_v2 = test_bands == bands[0]["name"]
    flagged_v1 = p_v1 >= 0.60  # V1's own configured threshold

    def model_block(probability):
        return {
            **score_metrics(y_test, probability),
            "capacity": capacity_metrics(y_test, probability),
            "calibration": calibration_table(y_test, probability),
        }

    # 4. Artifacts (candidate only)
    candidate_dir = Path(candidate_dir)
    candidate_dir.mkdir(parents=True, exist_ok=True)

    metadata = build_feature_metadata(CURRENT, model, X_train)
    risk_band_config = {
        "model_version": CURRENT.version,
        "method": (
            "Capacity-based bands. Students are ranked by model score; the cut-offs "
            "are the scores separating the top 10% and top 30% of the training "
            "split's out-of-fold (cross-validated) scores."
        ),
        "score_definition": "Model-estimated dropout probability (calibrated on cross-validated training data).",
        "percentile_definition": (
            "Relative risk percentile: the share of reference students (training "
            "split, out-of-fold scores) whose score is lower. A ranking, not a probability."
        ),
        "bands": bands,
        "percentile_reference": percentile_grid(oof),
    }

    model_path = candidate_dir / "dropout_model.joblib"
    joblib.dump(model, model_path)
    (candidate_dir / "feature_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (candidate_dir / "risk_bands.json").write_text(json.dumps(risk_band_config, indent=2) + "\n", encoding="utf-8")

    # 5. Reproducibility comparison with the live model
    comparison = None
    compare_with = Path(compare_with) if compare_with else None
    if compare_with and compare_with.exists():
        reference = joblib.load(compare_with)
        p_ref = reference.predict_proba(X_test[list(reference.feature_names_in_)])[:, 1]
        max_diff = float(np.max(np.abs(p_ref - p_v2)))
        comparison = {
            "reference_model": display_path(compare_with),
            "reference_inputs": list(getattr(reference, "feature_names_in_", [])),
            "max_abs_probability_difference_on_test": max_diff,
            "tolerance": MATCH_TOLERANCE,
            "matches_reference": bool(max_diff <= MATCH_TOLERANCE),
        }

    # 6. Promotion checks
    v1_auc = roc_auc_score(y_test, p_v1)
    v2_auc = roc_auc_score(y_test, p_v2)
    checks = {
        "gender_not_a_model_input": "Gender" not in model.feature_names_in_,
        "model_inputs_match_metadata": list(model.feature_names_in_) == metadata["model_inputs"],
        "roc_auc_not_materially_worse_than_v1": bool(v2_auc >= v1_auc - MAX_ROC_AUC_DROP),
        "brier_score_better_than_v1": bool(brier_score_loss(y_test, p_v2) < brier_score_loss(y_test, p_v1)),
        "log_loss_better_than_v1": bool(log_loss(y_test, p_v2) < log_loss(y_test, p_v1)),
        "bands_ordered": all(
            bands[i]["min_score"] > bands[i + 1]["min_score"] for i in range(len(bands) - 1)
        ),
        "band_dropout_rates_decrease": all(
            bands[i]["validation"]["observed_dropout_rate"] > bands[i + 1]["validation"]["observed_dropout_rate"]
            for i in range(len(bands) - 1)
        ),
    }

    classifier = model.named_steps["classifier"]
    coefficients = sorted(
        zip(model.named_steps["preprocessor"].get_feature_names_out(), classifier.coef_[0]),
        key=lambda item: -abs(item[1]),
    )

    report = {
        "report_version": 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": (
            "Benchmark dataset of unverified provenance: these results describe model "
            "behaviour on this dataset only and do not establish suitability for real "
            "intervention decisions. All test metrics use the held-out test split, which "
            "was not used for any modelling choice. Feature-selection and calibration "
            "evidence: reports/m1_experiments.json."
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
            "missing_values": {c: int(n) for c, n in df.isna().sum().items() if n > 0},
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
            "validation_method": f"{CV_FOLDS}-fold stratified cross-validation on the training split (out-of-fold scores)",
        },
        "model": {
            "version": CURRENT.version,
            "description": CURRENT.description,
            "type": "sklearn Pipeline: ColumnTransformer + LogisticRegression",
            "numeric_features": list(CURRENT.numeric),
            "categorical_features": list(CURRENT.categorical),
            "excluded_columns": metadata["excluded_columns"],
            "numeric_preprocessing": "median imputation, then StandardScaler",
            "categorical_preprocessing": "most-frequent imputation, then OneHotEncoder(handle_unknown='ignore')",
            "classifier_params": {
                k: v for k, v in classifier.get_params().items()
                if k in ("C", "class_weight", "max_iter", "solver", "random_state")
            },
            "calibration": (
                "No separate calibrator. Removing class_weight='balanced' gave probabilities as "
                "well calibrated as sigmoid calibration and better than isotonic "
                "(see m1_experiments.json), so the simpler single model was kept."
            ),
            "encoded_feature_count": int(len(coefficients)),
            "intercept": r(classifier.intercept_[0]),
            "coefficients_by_magnitude": [{"feature": n, "coefficient": r(v)} for n, v in coefficients],
        },
        "validation_out_of_fold": {
            **score_metrics(y_train, oof),
            "capacity": capacity_metrics(y_train, oof),
            "calibration": calibration_table(y_train, oof),
        },
        "risk_bands": {
            "method": risk_band_config["method"],
            "bands": bands,
            "test": band_summary(y_test, test_bands, band_names),
            "test_flagged_high_or_medium": flag_metrics(y_test, flagged_v2),
            "test_flagged_high_only": flag_metrics(y_test, high_v2),
        },
        "test": {
            "v2_current": model_block(p_v2),
            "v1_original": {
                **model_block(p_v1),
                "at_threshold_0_6": flag_metrics(y_test, flagged_v1),
            },
            "gpa_only_baseline": model_block(p_gpa),
            "roc_auc_difference_v2_minus_v1": r(v2_auc - v1_auc),
        },
        "fairness_audit_gender": {
            "note": (
                "Gender is not a model input. It is used here only to measure whether "
                "outcomes differ between groups. Flagged = High or Medium band for v2; "
                "probability >= 0.60 for v1."
            ),
            "v2_current": fairness_by_group(y_test, p_v2, flagged_v2, gender_test),
            "v1_original": fairness_by_group(y_test, p_v1, flagged_v1, gender_test),
        },
        "comparison_with_live_model": comparison,
        "promotion_checks": checks,
        "artifacts": {
            "candidate_dir": display_path(candidate_dir),
            "files": ["dropout_model.joblib", "feature_metadata.json", "risk_bands.json"],
        },
    }

    report_out = Path(report_out)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


# ============================================================
# PROMOTION
# ============================================================

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def promote(candidate_dir, report):
    """Archive the live model and copy the candidate artifacts into ML/models/."""

    failed = [name for name, ok in report["promotion_checks"].items() if not ok]
    if failed:
        raise SystemExit(f"Promotion refused; failed checks: {failed}")

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    if LIVE_MODEL.exists():
        live = joblib.load(LIVE_MODEL)
        is_v1 = "Gender" in getattr(live, "feature_names_in_", [])
        target = V1_ARCHIVE if is_v1 else ARCHIVE_DIR / f"dropout_model_{sha256_file(LIVE_MODEL)[:12]}.joblib"

        if target.exists() and sha256_file(target) != sha256_file(LIVE_MODEL):
            raise SystemExit(f"Refusing to overwrite a different archived model at {target}")

        if not target.exists():
            shutil.copy2(LIVE_MODEL, target)

        if sha256_file(target) != sha256_file(LIVE_MODEL):
            raise SystemExit("Archive copy verification failed; live model left in place.")

    candidate_dir = Path(candidate_dir)
    for name, live_path in (
        ("dropout_model.joblib", LIVE_MODEL),
        ("feature_metadata.json", LIVE_METADATA),
        ("risk_bands.json", LIVE_RISK_BANDS),
    ):
        shutil.copy2(candidate_dir / name, live_path)

    return [display_path(p) for p in (LIVE_MODEL, LIVE_METADATA, LIVE_RISK_BANDS)]


# ============================================================
# COMMAND LINE
# ============================================================

def print_summary(report):

    v2 = report["test"]["v2_current"]
    v1 = report["test"]["v1_original"]
    base = report["test"]["gpa_only_baseline"]

    print(f"Student Root - training complete (model {report['model']['version']})")
    print(f"  Train / test rows : {report['split']['train_rows']} / {report['split']['test_rows']}")
    print(f"  Split fingerprint : {report['split']['test_student_ids_sha256'][:16]}...")
    print("  Test results       v2 (current)   v1 (original)   GPA-only")
    for key, name in (("roc_auc", "ROC-AUC"), ("pr_auc_average_precision", "PR-AUC"),
                      ("brier_score", "Brier"), ("log_loss", "Log loss")):
        print(f"    {name:15s} {v2[key]:>10.4f}   {v1[key]:>12.4f}   {base[key]:>9.4f}")

    print("  Risk bands on test:")
    for name, row in report["risk_bands"]["test"].items():
        print(f"    {name:6s} {row['students']:>5d} students, observed dropout rate {row['observed_dropout_rate']:.3f}")

    comparison = report["comparison_with_live_model"]
    if comparison:
        verdict = "MATCHES" if comparison["matches_reference"] else "differs from"
        print(f"  Candidate {verdict} live model (max prob. diff {comparison['max_abs_probability_difference_on_test']:.2e})")

    failed = [k for k, ok in report["promotion_checks"].items() if not ok]
    print(f"  Promotion checks  : {'all passed' if not failed else 'FAILED: ' + ', '.join(failed)}")


def parse_args(argv=None):

    parser = argparse.ArgumentParser(description="Train and evaluate the Student Root dropout-risk model.")
    parser.add_argument("--candidate-dir", default=CANDIDATE_DIR)
    parser.add_argument("--report-out", default=DEFAULT_REPORT_OUT)
    parser.add_argument("--compare-with", default=LIVE_MODEL)
    parser.add_argument("--require-match", action="store_true",
                        help="exit with an error unless the candidate matches the --compare-with model")
    parser.add_argument("--promote", action="store_true",
                        help="if all promotion checks pass, archive the live model and install the candidate")

    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    result = train_and_evaluate(args.candidate_dir, args.report_out, args.compare_with)
    print_summary(result)

    if args.promote:
        installed = promote(args.candidate_dir, result)
        print(f"  Promoted: {', '.join(installed)}")

    comparison = result["comparison_with_live_model"]
    if args.require_match and not (comparison and comparison["matches_reference"]):
        sys.exit(1)
